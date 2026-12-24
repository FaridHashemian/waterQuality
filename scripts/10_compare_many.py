"""Step 10: score every embedding with every prediction head, whole points held out.

    python scripts/10_compare_many.py

Needs outputs/09_embeddings (step 9). The tiles of a point always stay together, and scores are
computed on one prediction per point, because 32 tiles of one point still share one lab value.

With hundreds of combinations the top score is high by luck alone. So the whole search is
repeated on shuffled lab values (500 times), and the report shows the best score that luck
gives next to the leaderboard. A target passes only if its best model beats luck with
p < 0.05 / 3 (three targets), with and without its censored point.

Finished parts are saved, so an interrupted run continues where it stopped.

Writes outputs/10_compare_many/: results.md, leaderboard.csv, predictions.csv, luck_check.png
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                          # noqa: E402
from wq.dl_utils import pick_device                                            # noqa: E402
from wq.evaluation import metrics                                              # noqa: E402
from wq.labels import load_full_labels                                         # noqa: E402
from wq.manyheads import (HEADS, LINEAR_HEADS, compress, linear_weights, mlp_predict,  # noqa: E402
                          nonlinear_predict)

CENSORED_POINT = {"potassium": 12, "turbidity": 15}      # lab ">12" and "<1", as in steps 6 and 7
ALPHA = 0.05 / len(config.TARGETS)
SAVE_VERSION = "1"                                       # change when the heads change


def make_rows(lab: pd.DataFrame, pts: list[int], n_perm: int) -> list[dict]:
    """One row per target and point set. The same shuffles are used for every model."""
    rows = []
    for k, t in enumerate(config.TARGETS):
        for drop in (None, CENSORED_POINT.get(t)):
            if drop is None and any(r["target"] == t for r in rows):
                continue
            ids = [p for p in pts if p != drop]
            y = lab.loc[ids, f"{t}_mean"].to_numpy(float)
            rng = np.random.default_rng([k, drop or 0])
            Y = np.column_stack([y, rng.permuted(np.tile(y[:, None], (1, n_perm)), axis=0)])
            rows.append({"target": t, "points": f"without W{drop}" if drop else "all points", "ids": ids, "Y": Y})
    return rows


def load_embedding(path: Path):
    with np.load(path) as z:
        return z["emb"], z["point_id"], z["capture_idx"], str(z["family"]), str(z["stamp"]), bool(z["pretrained"])


def save(path: Path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def is_done(path: Path, key: str) -> bool:
    if not path.exists():
        return False
    with np.load(path) as z:
        return str(z["key"]) == key


def cpu_part(emb_path: Path, out: Path, key: str, rows: list[dict]) -> str:
    emb, g, c, *_ = load_embedding(emb_path)
    Z = compress(emb)
    weights, res = {}, {}
    for r, row in enumerate(rows):
        ids = tuple(row["ids"])
        if ids not in weights:
            weights[ids] = linear_weights(Z, g, c, list(ids))
        for h in LINEAR_HEADS:
            res[f"{r}|{h}"] = (weights[ids][h] @ row["Y"]).astype(np.float32)
        for h, v in nonlinear_predict(Z, g, c, list(ids), row["Y"]).items():
            res[f"{r}|{h}"] = v.astype(np.float32)
    save(out, key=key, **res)
    return emb_path.stem


def mlp_part(emb_path: Path, out: Path, key: str, rows: list[dict], device: str):
    emb, g, *_ = load_embedding(emb_path)
    Z = compress(emb)
    res, sets = {}, {}
    for r, row in enumerate(rows):
        sets.setdefault(tuple(row["ids"]), []).append(r)
    for ids, members in sets.items():                    # targets with the same points train together
        P = mlp_predict(Z, g, list(ids), np.concatenate([rows[r]["Y"] for r in members], 1), device)
        for r, part in zip(members, np.split(P, len(members), axis=1)):
            res[f"{r}|tile_mlp"] = part.astype(np.float32)
    save(out, key=key, **res)


def skill(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """1 - SSE(model) / SSE(average of the other points), per column."""
    base = (Y.sum(0) - Y) / (len(Y) - 1)
    return 1 - ((P - Y) ** 2).sum(0) / ((base - Y) ** 2).sum(0)


def plot(rows, best, luck, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(rows), figsize=(3.1 * len(rows), 6), squeeze=False)
    for j, (row, b, null) in enumerate(zip(rows, best, luck)):
        ax[0, j].hist(null, bins=30, color="#9aa5b1")
        ax[0, j].axvline(b["skill"], color="#c0392b", lw=2)
        ax[0, j].set_title(f"{row['target']}, {row['points']}", fontsize=9)
        ax[0, j].set_xlabel("best score of the whole search", fontsize=8)
        y, p = row["Y"][:, 0], b["pred"]
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax[1, j].plot(lim, lim, color="#9aa5b1", lw=1)
        ax[1, j].scatter(y, p, s=18, color="#c0392b")
        for q, a, d in zip(row["ids"], y, p):
            ax[1, j].annotate(str(q), (a, d), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax[1, j].set_xlabel("lab value", fontsize=8)
        ax[1, j].set_title(b["name"], fontsize=7)
    ax[0, 0].set_ylabel("shuffled searches", fontsize=8)
    ax[1, 0].set_ylabel("held-out prediction", fontsize=8)
    fig.suptitle("Top: best score on real labels (red) against the same search on shuffled labels (grey)", fontsize=10)
    fig.tight_layout(); fig.savefig(png, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--emb-dir", type=Path, default=config.OUTPUTS / "09_embeddings")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "10_compare_many")
    ap.add_argument("--n-perm", type=int, default=500, help="shuffled searches")
    ap.add_argument("--jobs", type=int, default=4, help="processor cores to use")
    ap.add_argument("--allow-random-weights", action="store_true", help="smoke test only")
    args = ap.parse_args()
    root = config.find_data_root(args.data_root)
    print(f"Data folder: {root}")
    files, stamps = [], {}
    for f in sorted(args.emb_dir.glob("*__*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        *_, stamp, pretrained = load_embedding(f)
        if pretrained or args.allow_random_weights:
            files.append(f)
            stamps.setdefault(f.stem.split("__")[0], set()).add(stamp)
    if not files:
        sys.exit(f"No embeddings in {args.emb_dir}: run scripts/09_embed_many.py first")
    if any(len(s) > 1 for s in stamps.values()):
        sys.exit("Some embeddings come from older tiles. Run scripts/09_embed_many.py again.")
    lab, _ = load_full_labels(root / config.LABELS_FULL)
    lab = lab.set_index("point_id")
    pts = [int(p) for p in np.unique(load_embedding(files[0])[1]) if p in lab.index]
    if len(pts) < len(lab):
        print(f"Note: no tiles for points {sorted(set(lab.index) - set(pts))}; they are left out.")
    rows = make_rows(lab, pts, args.n_perm)
    parts = args.out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    base_key = hashlib.sha1(b"".join(r["Y"].tobytes() + bytes(r["ids"]) for r in rows)).hexdigest()[:12]
    keys = {f: f"{SAVE_VERSION}|{base_key}|{hashlib.sha1(f.read_bytes()).hexdigest()}" for f in files}
    print(f"{len(files)} embeddings x {len(HEADS)} heads, {args.n_perm} shuffled searches")

    t0 = time.time()
    cpu = {f: parts / f"{f.stem}.cpu.npz" for f in files}
    todo = [f for f in files if not is_done(cpu[f], keys[f])]
    print(f"Standard heads: {len(todo)} embeddings to do")
    done = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(cpu_part)(f, cpu[f], keys[f], rows) for f in todo)
    for i, name in enumerate(done, 1):
        print(f"  [{i}/{len(todo)}] {name}  {time.time() - t0:.0f}s", flush=True)
    device = pick_device()
    mlp = {f: parts / f"{f.stem}.mlp.npz" for f in files}
    todo = [f for f in files if not is_done(mlp[f], keys[f])]
    print(f"Neural-network head on {device}: {len(todo)} embeddings to do")
    for i, f in enumerate(todo, 1):
        mlp_part(f, mlp[f], keys[f], rows, device)
        print(f"  [{i}/{len(todo)}] {f.stem}  {time.time() - t0:.0f}s", flush=True)

    # ---------------- collect: observed scores, best-of-search on shuffled labels, averages
    board, preds, luck, best = [], [], [np.full(args.n_perm, -np.inf) for _ in rows], [None] * len(rows)
    total = [{h: np.zeros_like(r["Y"]) for h in HEADS} for r in rows]

    def add(r, version, model, family, head, P):
        row = rows[r]
        s = skill(P, row["Y"])
        luck[r][:] = np.maximum(luck[r], s[1:])
        mm = metrics(row["Y"][:, 0], P[:, 0])
        board.append({"target": row["target"], "points": row["points"], "tiles": version, "model": model,
                      "family": family, "head": head, "skill": s[0], "R2": mm["R2"], "RMSE": mm["RMSE"], "MAE": mm["MAE"]})
        preds.extend({"target": row["target"], "points": row["points"], "tiles": version, "model": model,
                      "head": head, "point_id": q, "y_true": a, "y_pred": b}
                     for q, a, b in zip(row["ids"], row["Y"][:, 0], P[:, 0]))
        if best[r] is None or s[0] > best[r]["skill"]:
            best[r] = {"skill": s[0], "pred": P[:, 0], "name": f"{model}, {head}, {version} tiles",
                       "RMSE": mm["RMSE"], "R2": mm["R2"]}

    for f in files:
        version, model = f.stem.split("__")
        family = load_embedding(f)[3]
        for part in (cpu[f], mlp[f]):
            with np.load(part) as z:
                for k in z.files:
                    if k == "key":
                        continue
                    r, head = k.split("|")
                    P = z[k].astype(np.float64)
                    total[int(r)][head] += P / len(files)
                    add(int(r), version, model, family, head, P)
    for r in range(len(rows)):
        for h in HEADS:
            add(r, "all", "average of all models", "Ensemble", h, total[r][h])

    board, n_tried = pd.DataFrame(board), len(files) * len(HEADS) + len(HEADS)
    verdict = []
    for row, b, null in zip(rows, best, luck):
        p = (np.sum(null >= b["skill"]) + 1) / (args.n_perm + 1)
        base = (row["Y"][:, 0].sum() - row["Y"][:, 0]) / (len(row["ids"]) - 1)
        verdict.append({"target": row["target"], "points": row["points"], "best model": b["name"],
                        "score": b["skill"], "typical best by luck": np.median(null),
                        "top 5% by luck": np.quantile(null, 0.95), "p": p, "RMSE": b["RMSE"],
                        "RMSE of average": metrics(row["Y"][:, 0], base)["RMSE"],
                        "passed": bool(b["skill"] > 0 and p < ALPHA)})
    verdict = pd.DataFrame(verdict)
    passed = [t for t in config.TARGETS if verdict.loc[verdict["target"] == t, "passed"].all()]
    single = board[board["family"] != "Ensemble"]
    light = single.pivot_table(index=["target", "points"], columns="tiles", values="skill", aggfunc="median").reset_index()
    heads = single.pivot_table(index="head", columns=["target"], values="skill", aggfunc="median").reset_index()

    board = board.sort_values(["target", "points", "skill"], ascending=[True, True, False])
    board.to_csv(args.out / "leaderboard.csv", index=False)
    pd.DataFrame(preds).to_csv(args.out / "predictions.csv", index=False)
    plot(rows, best, luck, args.out / "luck_check.png")
    lines = ["# Many models on 32 tiles per photo (whole points held out)", "",
             f"{n_tried} combinations tried per row: {len(files)} embeddings x {len(HEADS)} heads, plus averages.", "",
             f"**Targets that pass every row: {', '.join(passed) or 'none'}**", "",
             verdict.round(3).to_markdown(index=False), "",
             "score: 0 = same as guessing the average of the other points, 1 = perfect. 'Typical best by luck' is the "
             f"best score the same search finds on shuffled lab values. passed = p < {ALPHA:.4f}. Steps 5 to 7 used the "
             "same points, so the p-values are slightly optimistic, and a pass still needs new samples to confirm it.", "",
             "## Did the lighting correction help?", "", "Median score over all models and heads:", "",
             light.round(3).to_markdown(index=False), "",
             "raw = original JPG, light = corrected JPG, ms = calibrated multispectral bands.", "",
             "## Prediction heads", "", "Median score over all embeddings and point sets:", "",
             heads.round(3).to_markdown(index=False), "", "## Top 10 per target", ""]
    for (t, q), d in board.groupby(["target", "points"], sort=False):
        lines += [f"### {t}, {q}", "", d.head(10).drop(columns=["target", "points"]).round(3).to_markdown(index=False), ""]
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:9]))
    print(f"\nWrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
