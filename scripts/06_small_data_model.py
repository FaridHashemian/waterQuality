"""Step 6: the simplest models that fit 15 points, with a pass/fail check.

Needs outputs/02_features/features_by_capture.csv (step 2). No GPU; about a minute.

    python scripts/06_small_data_model.py

What it does
  1. Label noise: how far the two lab replicates of a point disagree, and the R2 ceiling
     that puts on any model.
  2. Models fixed in advance, one row per point, strongly shrunk ridge, no tuning:
         ratio     red/green
         color     red, red/green, NIR/red
         rgb       red and green share of the RGB photo colour
         handheld  the same three "color" features from the 18-band sensor. It needs a
                   sensor reading at the point, so it is NOT an image model.
     Each target is run on all points and again without its censored point.
  3. Gate: an image model passes only if it beats guessing the average on held-out points
     and the best-of-family permutation p-value is below 0.05. A model file is saved only
     when the target passes with and without its censored point.
  4. Split check: the same forest scored with captures split at random (captures of one
     point on both sides) and with whole points held out, on real and on shuffled labels.
     A high score on shuffled labels means the split is leaking the answer.

Please do not add candidates until one passes: with 15 points one eventually will by luck.

Writes outputs/06_small_data/: results.md, label_noise.csv, metrics.csv, predictions.csv,
split_check.csv, and model_<target>.joblib for each target that passes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                         # noqa: E402
from wq.evaluation import metrics                                             # noqa: E402
from wq.labels import SPEC_COLS, load_full_labels                             # noqa: E402
from wq.smalldata import family_pvalue, label_reliability, lopo_weights       # noqa: E402

IMAGE_MODELS = {
    "ratio": ["w5m_R_over_G"],
    "color": ["log_red", "w5m_R_over_G", "w5m_NIR_over_R"],
    "rgb": ["rgb_w5m_chroma_r", "rgb_w5m_chroma_g"],
}
HANDHELD = ["log_red", "R_over_G", "NIR_over_R"]
CENSORED_POINT = {"potassium": 12, "turbidity": 15}      # lab ">12" and "<1"
SHRINK = 1.0
ALPHA = 0.05


def point_features(path: Path) -> pd.DataFrame:
    """Median over the captures that have the sample point on water."""
    cap = pd.read_csv(path)
    cap = cap[cap["point_on_water"] == True]             # noqa: E712
    cap["log_red"] = np.log(cap["w5m_R_median"])
    cols = sorted({c for cs in IMAGE_MODELS.values() for c in cs})
    return cap.groupby("point_id")[cols].median()


def handheld_features(spectra: pd.DataFrame) -> pd.DataFrame:
    """Median of the last 3 readings per point (the first ones drift downward). 0 = dropout."""
    s = spectra.copy()
    s[SPEC_COLS] = s[SPEC_COLS].replace(0, np.nan)
    m = s.groupby("point_id").tail(3).groupby("point_id")[SPEC_COLS].median()
    return pd.DataFrame({"log_red": np.log(m["645nm"]), "R_over_G": m["645nm"] / m["560nm"],
                         "NIR_over_R": m["860nm"] / m["645nm"]})


def split_check(cap: pd.DataFrame, lab: pd.DataFrame, n_shuffle: int = 5) -> pd.DataFrame:
    cap = cap[cap["point_on_water"] == True]             # noqa: E712
    cols = [c for c in cap.columns if c.startswith(("w", "rgb_")) and not c.endswith("_n_px")
            and pd.api.types.is_numeric_dtype(cap[c]) and c != "water_frac_image"
            and cap[c].notna().all()]
    X, g = cap[cols].to_numpy(float), cap["point_id"].to_numpy()
    splits = {"random split of captures": KFold(5, shuffle=True, random_state=0),
              "whole points held out": GroupKFold(5)}
    rng = np.random.default_rng(0)
    rows = []
    for t in config.TARGETS:
        y = lab[f"{t}_mean"]
        for kind in ("real", "shuffled"):
            versions = [y] if kind == "real" else [
                pd.Series(rng.permutation(y.to_numpy()), index=y.index) for _ in range(n_shuffle)]
            for name, cv in splits.items():
                r2 = [metrics(v.loc[g], cross_val_predict(
                    RandomForestRegressor(100, random_state=0, n_jobs=-1), X, v.loc[g].to_numpy(),
                    groups=g if isinstance(cv, GroupKFold) else None, cv=cv))["R2"] for v in versions]
                rows.append({"target": t, "labels": kind, "split": name, "R2": float(np.mean(r2))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--features", type=Path, default=config.OUTPUTS / "02_features" / "features_by_capture.csv")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "06_small_data")
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()
    root = config.find_data_root(args.data_root)
    print(f"Data folder: {root}")
    if not args.features.exists():
        sys.exit(f"{args.features} not found: run scripts/02_build_features.py first")
    args.out.mkdir(parents=True, exist_ok=True)

    lab, spectra = load_full_labels(root / config.LABELS_FULL)
    lab = lab.set_index("point_id")
    img, hand = point_features(args.features), handheld_features(spectra)
    n_img = sum(img[c].notna().all(axis=1).sum() == len(lab) for c in IMAGE_MODELS.values())
    if n_img < len(IMAGE_MODELS):
        print("Note: some points lack image features; every image model uses only the complete points.")
    complete = img.dropna().index.intersection(lab.index)

    noise, mets, preds, verdicts = [], [], [], []
    for t in config.TARGETS:
        runs = [("all points", [])]
        if t in CENSORED_POINT:
            runs.append((f"without point {CENSORED_POINT[t]}", [CENSORED_POINT[t]]))
        for run, drop in runs:
            L = lab.drop(index=drop)
            rel = label_reliability(L[f"{t}_rep1"], L[f"{t}_rep2"])
            noise.append({"target": t, "points": run, **rel})

            pts = [p for p in complete if p not in drop]
            y = lab.loc[pts, f"{t}_mean"].to_numpy(float)
            Ws = {m: lopo_weights(img.loc[pts, c].to_numpy(), SHRINK) for m, c in IMAGE_MODELS.items()}
            obs, p, p_best = family_pvalue(Ws, y, args.n_perm)
            best = max(obs, key=obs.get)
            passed = obs[best] > 0 and p_best < ALPHA
            verdicts.append({"target": t, "points": run, "best image model": best,
                             "skill": obs[best], "family_p": p_best, "passed": passed})

            hp = [q for q in pts if hand.loc[q, HANDHELD].notna().all()]
            yh = lab.loc[hp, f"{t}_mean"].to_numpy(float)
            Wh = {"handheld": lopo_weights(hand.loc[hp, HANDHELD].to_numpy(), SHRINK)}
            obs_h, p_h, _ = family_pvalue(Wh, yh, args.n_perm)

            everything = [("average (baseline)", pts, y, lopo_weights(np.empty((len(pts), 0))), 0.0, np.nan)]
            everything += [(m, pts, y, W, obs[m], p[m]) for m, W in Ws.items()]
            everything += [("handheld", hp, yh, Wh["handheld"], obs_h["handheld"], p_h["handheld"])]
            for m, ids, yy, W, sk, pv in everything:
                yhat = W @ yy
                mm = metrics(yy, yhat)
                mets.append({"target": t, "points": run, "model": m, "n": len(ids), "RMSE": mm["RMSE"],
                             "MAE": mm["MAE"], "R2": mm["R2"], "skill_vs_average": sk, "p": pv})
                preds += [{"target": t, "points": run, "model": m, "point_id": q, "y_true": a, "y_pred": b}
                          for q, a, b in zip(ids, yy, yhat)]

            if not drop:
                final = make_pipeline(StandardScaler(), Ridge(alpha=SHRINK * len(pts)))
                final.fit(img.loc[pts, IMAGE_MODELS[best]].to_numpy(), y)
                bundle = {"model": final, "features": IMAGE_MODELS[best], "target": t,
                          "lopo_rmse": metrics(y, Ws[best] @ y)["RMSE"]}

        # save only if every row of this target passed, so one point cannot decide it
        model_path = args.out / f"model_{t}.joblib"
        model_path.unlink(missing_ok=True)               # never leave a stale model behind
        if all(v["passed"] for v in verdicts if v["target"] == t):
            joblib.dump(bundle, model_path)

    noise, mets, verdicts = pd.DataFrame(noise), pd.DataFrame(mets), pd.DataFrame(verdicts)
    check = split_check(pd.read_csv(args.features), lab)
    noise.to_csv(args.out / "label_noise.csv", index=False)
    mets.to_csv(args.out / "metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(args.out / "predictions.csv", index=False)
    check.to_csv(args.out / "split_check.csv", index=False)

    lines = ["# Small-data models (leave-one-point-out)", "", "## Verdict", "",
             verdicts.round(3).to_markdown(index=False), "",
             f"passed = beats guessing the average and family_p < {ALPHA}. family_p already accounts for "
             f"choosing the best of {len(IMAGE_MODELS)} image models, but not for the several "
             "target/point-set rows in this table. A pass on only one of a target's two rows "
             "depends on a single point, so no model is saved for it.", "",
             "## Label noise", "", noise.round(2).to_markdown(index=False), "",
             "reliability is roughly the highest R2 a perfect model could reach against these lab averages. "
             "At or below 0, the replicates disagree as much as the points differ. Censored replicates use "
             "half the limit (\"<1\") or the limit (\">12\").", "",
             "## All models", "", mets.round(3).to_markdown(index=False), "",
             "skill_vs_average: 0 = same as guessing the average, 1 = perfect. "
             "handheld needs a sensor reading at the point; it is not an image model.", "",
             "## Split check (random forest)", "",
             check.pivot(index=["target", "labels"], columns="split", values="R2").round(2)
             .reset_index().to_markdown(index=False), "",
             "If the random split scores well on shuffled labels, its score says nothing about new points."]
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
