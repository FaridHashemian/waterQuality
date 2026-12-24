"""Step 11: train DINOv2 on about 200 clips per photo.

    python scripts/11_dinov2_clips.py

Clips overlap, come in three sizes (3.6, 5.4 and 7.2 m of water) and are centred within 15 m of
the sample point, from the light-corrected photos (wq/lighting.py). DINOv2 itself is trained,
with LoRA, on nitrate, potassium and turbidity together. One recipe, fixed in advance.

It is scored in two ways:
  A. Whole points held out: 15 trainings, each predicting a point it never saw. This is the
     score that says how the model does on new water.
  B. Random split of clips, 80/20, as in the earlier ResNet scripts. Clips of every point are
     on both sides, so the network can recognise the point. NOT evidence of a working
     model; it is run on real and on shuffled lab values to show that.

Luck check for A: the 15 trainings are repeated with lab values shuffled between points,
at least 19 times. A target can only pass (p < 0.05 / 3) if none of 99 shuffles does as
well, so the run stops as soon as no target can pass any more.

Every training is saved. After an interruption, run the same command and it continues.

Writes outputs/11_dinov2_clips/: results.md, predictions.csv, scores.csv, scatter.png,
clips_preview.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                          # noqa: E402
from wq.dl_utils import pick_device                                            # noqa: E402
from wq.features import capture_features                                       # noqa: E402
from wq.finetune import RECIPE, ClipBank, build_model, predict, sample_clips, train  # noqa: E402
from wq.geometry import gsd_m                                                  # noqa: E402
from wq.labels import load_full_labels                                         # noqa: E402
from wq.lighting import correct_photo_tile, fit_radial, pooled_median, shot_reference, to_uint8  # noqa: E402
from wq.metadata import build_inventory, captures_table                        # noqa: E402

CENSORED_POINT = {"potassium": 12, "turbidity": 15}
ALPHA = 0.05 / len(config.TARGETS)
MIN_SHUFFLES = 19
PATCH_RADIUS_M = 19.0            # clip centres within 15 m, plus half of the largest clip
TEST_CLIPS_PER_POINT = 96
RANDOM_SPLIT_STEPS = 600
MODEL = "vit_base_patch14_reg4_dinov2.lvd142m"


def save(path: Path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


# ------------------------------------------------------------------ clips
def photo_patch(paths, metas, lat, lon, n_clips, seed):
    f, layers = capture_features(paths, metas, lat, lon, return_layers=True)
    if not f["point_on_water"]:
        return None
    mr, mg = metas["RGB"], metas["G"]
    g = gsd_m(mr)
    pc, pr = layers["rgb_point"]
    h = int(PATCH_RADIUS_M / g)
    r0, c0 = max(0, int(pr) - h), max(0, int(pc) - h)
    win = np.s_[r0: int(pr) + h, c0: int(pc) + h]
    clips = sample_clips(layers["rgb_mask"][win], pr - r0, pc - c0, g, n_clips, seed=seed)
    if not len(clips):
        return None
    ref = shot_reference(layers, mr, mg, g / gsd_m(mg))
    return {"photo": layers["rgb"][win], "clips": clips, "origin": np.array([r0, c0]),
            "centre": np.array([mr["cy"], mr["cx"]]), **ref}


def build_clips(root: Path, out: Path, n_clips: int, lab: pd.DataFrame):
    inv = build_inventory(root / config.JULY_DIR)
    cap = captures_table(inv)
    cap = cap[cap["complete"]]
    meta_by_path = inv.set_index("path").to_dict("index")
    folder = out / "photos"
    folder.mkdir(parents=True, exist_ok=True)
    D, t0 = [], time.time()
    for i, (_, c) in enumerate(cap.iterrows(), 1):
        pid, idx = int(c["point_id"]), int(c["capture_idx"])
        f = folder / f"W{pid:02d}_{idx:04d}_{n_clips}.npz"
        if not f.exists():
            paths = {k: c[k] for k in ["G", "R", "RE", "NIR", "RGB"]}
            metas = {k: meta_by_path[p] for k, p in paths.items()}
            try:
                d = photo_patch(paths, metas, lab.loc[pid, "lat"], lab.loc[pid, "lon"], n_clips, idx)
            except Exception as e:                       # one bad photo must not stop the run
                print(f"[{i}/{len(cap)}] W{pid} {idx}: FAILED, skipped: {type(e).__name__}: {e}")
                continue
            save(f, point_id=pid, capture_idx=idx, **(d or {"clips": np.zeros((0, 3), int)}))
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        print(f"[{i}/{len(cap)}] W{pid} {idx}: {len(d['clips'])} clips  {time.time() - t0:.0f}s")
        if len(d["clips"]):
            D.append(d)
    if not D:
        sys.exit("No clips were made: no photo has its sample point on water.")
    return assemble(D)


def assemble(D: list[dict]):
    """Correct the light of every patch on one shared scale; return patches and the clip table."""
    radial = fit_radial(np.stack([d["radial_profile"] for d in D]))

    def corrected(d):
        H, W = d["photo"].shape[:2]
        yy, xx = np.ogrid[:H, :W]
        rad = np.hypot(yy + d["origin"][0] - d["centre"][0], xx + d["origin"][1] - d["centre"][1])
        rad = (rad / np.hypot(*d["centre"])).astype(np.float32)[..., None]
        return correct_photo_tile(d["photo"], d["gain"], float(d["glint_limit"]), rad, radial)

    med = pooled_median([corrected(d)[r: r + s, c: c + s] for d in D for r, c, s in d["clips"][:6]])
    patches = [to_uint8(corrected(d), med) for d in D]
    clips = np.concatenate([np.column_stack([np.full(len(d["clips"]), k), d["clips"]]) for k, d in enumerate(D)])
    points = np.repeat([int(d["point_id"]) for d in D], [len(d["clips"]) for d in D])
    return patches, clips, points


def preview(patches, clips, points, png, per_point=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pids = np.unique(points)
    fig, axes = plt.subplots(len(pids), per_point, figsize=(per_point, len(pids)), squeeze=False)
    for i, p in enumerate(pids):
        idx = np.flatnonzero(points == p)
        for ax, j in zip(axes[i], idx[np.linspace(0, len(idx) - 1, per_point).astype(int)]):
            k, r, c, s = clips[j]
            ax.imshow(patches[k][r: r + s, c: c + s]); ax.set_xticks([]); ax.set_yticks([])
        axes[i, 0].set_ylabel(f"W{p}", fontsize=8)
    fig.tight_layout(pad=0.3); fig.savefig(png, dpi=110); plt.close(fig)


# ------------------------------------------------------------------ scoring
def skill(P: np.ndarray, Y: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """1 - SSE(model) / SSE(average of the other points), per target, on the points in keep."""
    base = (Y.sum(0) - Y) / (len(Y) - 1)
    return 1 - ((P - Y)[keep] ** 2).sum(0) / ((base - Y)[keep] ** 2).sum(0)


def score_rows(pts):
    rows = []
    for t, name in enumerate(config.TARGETS):
        rows.append((t, name, "all points", np.ones(len(pts), bool)))
        if name in CENSORED_POINT and CENSORED_POINT[name] in pts:
            q = CENSORED_POINT[name]
            rows.append((t, name, f"without W{q}", np.asarray(pts) != q))
    return rows


def r2(y, p):
    return 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "11_dinov2_clips")
    ap.add_argument("--clips-per-photo", type=int, default=200)
    ap.add_argument("--max-shuffles", type=int, default=99)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--steps", type=int, default=RECIPE["steps"], help="smoke test only")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights; smoke test only")
    args = ap.parse_args()
    root = config.find_data_root(args.data_root)
    print(f"Data folder: {root}")
    args.out.mkdir(parents=True, exist_ok=True)
    lab, _ = load_full_labels(root / config.LABELS_FULL)
    lab = lab.set_index("point_id")
    patches, clips, points = build_clips(root, args.out, args.clips_per_photo, lab)
    preview(patches, clips, points, args.out / "clips_preview.png")
    run_all(patches, clips, points, lab, args)


def run_all(patches, clips, points, lab, args):
    device = pick_device()
    pts = [int(p) for p in np.unique(points)]
    Y = lab.loc[pts, [f"{t}_mean" for t in config.TARGETS]].to_numpy(float)
    where = np.searchsorted(pts, points)
    print(f"\n{len(clips)} clips from {len(patches)} photos of {len(pts)} points. Device: {device}")
    if device == "cpu":
        print("No GPU found: this will take days. Check that PyTorch was installed with CUDA.")
    h = hashlib.sha1(json.dumps([RECIPE, args.steps, args.model, args.no_pretrained, RANDOM_SPLIT_STEPS]).encode())
    for a in (Y, clips, points, *patches):
        h.update(np.ascontiguousarray(a).tobytes())
    runs = args.out / "runs" / h.hexdigest()[:10]        # other data or settings never mix with these
    runs.mkdir(parents=True, exist_ok=True)

    bank = ClipBank(patches, clips, points, device)
    state, micro = [None], [RECIPE["clips_per_step"]]

    def fit(train_idx, Yp, steps, seed):
        import torch
        torch.manual_seed(seed)
        model, state[0] = build_model(args.model, Yp.shape[1], not args.no_pretrained, RECIPE["rank"], device, state[0])
        used = np.unique(where[train_idx])
        mu, sd = Yp[used].mean(0), Yp[used].std(0) + 1e-12
        train(model, bank, train_idx, ((Yp - mu) / sd)[where], steps, seed, device, micro)
        return lambda idx: predict(model, bank, idx, device, micro) * sd + mu

    def shuffled(k):
        """Lab values moved between points; the three values of a point stay together."""
        return Y if k == 0 else Y[np.random.default_rng(1000 + k).permutation(len(Y))]

    timing = []

    def held_out(k):
        """Set k = 0 is the real lab values, k > 0 a shuffle."""
        f = runs / f"points_{k:03d}.npz"
        done = {}
        if f.exists():
            with np.load(f) as z:
                done = {int(i): z[i] for i in z.files}
        for i in range(len(pts)):
            if i in done:
                continue
            t0 = time.time()
            test = np.flatnonzero(where == i)
            test = test[np.linspace(0, len(test) - 1, min(TEST_CLIPS_PER_POINT, len(test))).astype(int)]
            done[i] = fit(np.flatnonzero(where != i), shuffled(k), args.steps, i)(test).mean(0)
            save(f, **{str(j): v for j, v in done.items()})
            timing.append(time.time() - t0)
            if len(timing) == 3:
                s = timing[-1]
                lo, hi = [(n + 1) * len(pts) * s / 3600 for n in (MIN_SHUFFLES, args.max_shuffles)]
                print(f"  One training takes {s:.0f}s. Expect about {lo:.1f} hours, or up to {hi:.1f} "
                      "if a target still looks promising after the first 19 shuffles.", flush=True)
        return np.stack([done[i] for i in range(len(pts))])

    # ---------------- A. whole points held out, then B. random split, then the luck check
    rows = score_rows(pts)
    print("\nA. Whole points held out, real lab values")
    P = held_out(0)
    real = [skill(P[:, [t]], Y[:, [t]], keep)[0] for t, _, _, keep in rows]
    for (_, name, which, _), s in zip(rows, real):
        print(f"  {name}, {which}: {s:+.2f}")

    print("\nB. Random split of clips (not evidence of a working model)")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(clips))
    cut = int(0.8 * len(clips))
    split = {}
    for kind, k in (("real", 0), ("shuffled", 1)):
        f = runs / f"split_{kind}.npz"
        test = order[cut:][:1500]
        if not f.exists():
            save(f, pred=fit(order[:cut], shuffled(k), RANDOM_SPLIT_STEPS if args.steps == RECIPE["steps"] else args.steps,
                             99)(test))
        with np.load(f) as z:
            split[kind] = (shuffled(k)[where[test]], z["pred"])
        print(f"  {kind} lab values: R2 " + ", ".join(
            f"{t} {v:.2f}" for t, v in zip(config.TARGETS, r2(*split[kind]))), flush=True)

    print("\nLuck check for A")
    luck = []

    def can_pass():
        """Targets whose every row is above zero and unbeaten by all shuffles so far."""
        return [t for t in config.TARGETS if all(
            real[j] > 0 and all(s[j] < real[j] for s in luck) for j, r in enumerate(rows) if r[1] == t)]

    for k in range(1, args.max_shuffles + 1):
        if len(luck) >= MIN_SHUFFLES and not can_pass():
            print("  No target can pass any more, so the check stops here.")
            break
        Ys = shuffled(k)
        Q = held_out(k)
        luck.append([skill(Q[:, [t]], Ys[:, [t]], keep)[0] for t, _, _, keep in rows])
        print(f"  shuffle {k}: " + ", ".join(f"{r[1][:4]} {s:+.2f}" for r, s in zip(rows, luck[-1])), flush=True)
    luck = np.array(luck).reshape(-1, len(rows))
    n = len(luck)
    report(rows, pts, Y, P, real, luck, split, can_pass() if 1 / (n + 1) < ALPHA else [], n, clips, patches, args)


def report(rows, pts, Y, P, real, luck, split, passed, n, clips, patches, args):
    table = []
    for j, (t, name, which, keep) in enumerate(rows):
        y, p = Y[keep, t], P[keep, t]
        base = ((Y[:, t].sum() - Y[:, t]) / (len(Y) - 1))[keep]
        table.append({"target": name, "points": which, "score": real[j],
                      "typical score by luck": np.median(luck[:, j]) if n else np.nan,
                      "best score by luck": luck[:, j].max() if n else np.nan,
                      "p": (np.sum(luck[:, j] >= real[j]) + 1) / (n + 1),
                      "R2": r2(y, p), "RMSE": np.sqrt(np.mean((p - y) ** 2)),
                      "RMSE of average": np.sqrt(np.mean((base - y) ** 2)), "passed": name in passed})
    table = pd.DataFrame(table)
    held = r2(Y, P)
    both = pd.DataFrame({"target": config.TARGETS, "A. new points, real lab values": held,
                         "B. random split, real lab values": r2(*split["real"]),
                         "B. random split, SHUFFLED lab values": r2(*split["shuffled"])})
    table.to_csv(args.out / "scores.csv", index=False)
    pd.DataFrame([{"target": t, "point_id": q, "y_true": Y[i, j], "y_pred": P[i, j]}
                  for j, t in enumerate(config.TARGETS) for i, q in enumerate(pts)]
                 ).to_csv(args.out / "predictions.csv", index=False)
    plot(pts, Y, P, split, args.out / "scatter.png")
    lines = ["# DINOv2 trained on clips", "",
             f"{len(clips)} clips from {len(patches)} photos of {len(pts)} points. Model: {args.model}, LoRA.", "",
             f"**Targets that pass: {', '.join(passed) or 'none'}**", "",
             "## The two ways of scoring (R2)", "", both.round(2).to_markdown(index=False), "",
             "Only column A says how the model does on new water. In B, clips of the same point are in both training "
             "and test. If B is also high on shuffled lab values, which mean nothing, the network is recognising the "
             "points and B is not evidence of a working model.", "",
             "## Whole points held out, with the luck check", "", table.round(3).to_markdown(index=False), "",
             f"score: 0 = same as guessing the average of the other points, 1 = perfect. Luck: {n} repeats with shuffled "
             f"lab values. passed = above zero and p < {ALPHA:.4f} in every row of the target. 'without W12' and 'without "
             "W15' leave that point out of the score, not out of the training. The same 15 points were used in steps 5 "
             "to 10, so a pass still needs new samples to confirm it."]
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nWrote {args.out.resolve()}")


def plot(pts, Y, P, split, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3, figsize=(10, 9.5))
    for j, t in enumerate(config.TARGETS):
        panels = [("A. New points", Y[:, j], P[:, j]),
                  ("B. Random split, real", split["real"][0][:, j], split["real"][1][:, j]),
                  ("B. Random split, SHUFFLED", split["shuffled"][0][:, j], split["shuffled"][1][:, j])]
        for i, (title, y, p) in enumerate(panels):
            a = ax[i, j]
            lim = [min(y.min(), p.min()), max(y.max(), p.max())]
            a.plot(lim, lim, color="#9aa5b1", lw=1)
            a.scatter(y, p, s=22 if i == 0 else 5, color="#c0392b" if i == 0 else "#34618d", alpha=1 if i == 0 else 0.4)
            if i == 0:
                for q, u, v in zip(pts, y, p):
                    a.annotate(str(q), (u, v), fontsize=7, xytext=(3, 2), textcoords="offset points")
            a.set_title(f"{title}: {t}, R2 {r2(y, p):.2f}", fontsize=9)
            a.set_xlabel("lab value", fontsize=8)
            if j == 0:
                a.set_ylabel("prediction", fontsize=8)
    fig.tight_layout(); fig.savefig(png, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
