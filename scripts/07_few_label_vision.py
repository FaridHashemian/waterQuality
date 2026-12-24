"""Step 7: two few-label recipes from the vision literature, fixed in advance.

Needs outputs/03_embeddings/emb_dinov3.npz (step 3; emb_dinov2.npz is the stand-in). No GPU.

    python scripts/07_few_label_vision.py

Both recipes average the frozen DINO tile embeddings per capture, compress them to a few
numbers without looking at any lab value, and fit a ridge with a fixed penalty:
    pca5     5 principal components. Closest published case: snap bean yield from photos of
             30 plants (arXiv 2612.00745), which used DINOv2 + 5 components + ridge. There
             the penalty was tuned; here it is fixed.
    repeat3  the 3 directions that agree most between captures of the same point relative to
             how much they differ between points. Adapted from the idea of keeping what
             repeats across replicates (arXiv 2612.21888); not that paper's algorithm.

Everything is fitted on the 14 training points of each fold. The compression never sees a
label, so predictions are linear in y and thousands of label shuffles are cheap.

Gate: a target passes only if its best recipe beats guessing the average with a best-of-two
permutation p-value below 0.05 / 3 (three targets), with and without its censored point.
These points were already used in steps 5 and 6, so even a pass needs new samples to confirm.

Writes outputs/07_few_label_vision/: results.md, metrics.csv, predictions.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                         # noqa: E402
from wq.evaluation import metrics                                             # noqa: E402
from wq.labels import load_full_labels                                        # noqa: E402
from wq.smalldata import family_pvalue, lopo_weights                          # noqa: E402

CENSORED_POINT = {"potassium": 12, "turbidity": 15}      # lab ">12" and "<1", as in step 6
SHRINK = 1.0
ALPHA = 0.05 / len(config.TARGETS)
N_PCA, N_REPEAT, N_REPEAT_PCA = 5, 3, 10


def capture_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """One unit-length mean embedding per capture, and the point each capture belongs to."""
    d = np.load(path)
    emb = d["emb"].astype(float)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    df = pd.DataFrame({"p": d["point_id"], "c": d["capture_idx"]})
    groups = df.groupby(["p", "c"]).indices
    X = np.stack([emb[i].mean(0) for i in groups.values()])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X, np.array([p for p, _ in groups])


def pca_projection(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k].T


def repeat_projection(X: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directions with the largest between-point / within-point variance, inside a small PCA."""
    mu, V = pca_projection(X, N_REPEAT_PCA)
    Z = (X - mu) @ V
    means = pd.DataFrame(Z).groupby(g).transform("mean").to_numpy()
    within, between = (Z - means).T @ (Z - means), means.T @ means
    k = Z.shape[1]
    within += 0.1 * np.trace(within) / k * np.eye(k) + 1e-12 * np.eye(k)
    _, U = eigh(between, within)                         # ascending eigenvalues
    return mu, V @ U[:, ::-1][:, :N_REPEAT]


def fold_weights(X: np.ndarray, g: np.ndarray, pts: list[int], recipe: str) -> np.ndarray:
    """W with W @ y = leave-one-point-out predictions; the projection is refitted per fold."""
    W = np.zeros((len(pts), len(pts)))
    use = np.isin(g, pts)
    for i, p in enumerate(pts):
        tr = use & (g != p)
        mu, V = pca_projection(X[tr], N_PCA) if recipe == "pca5" else repeat_projection(X[tr], g[tr])
        point_means = np.stack([((X[g == q] - mu) @ V).mean(0) for q in pts])
        W[i] = lopo_weights(point_means, SHRINK)[i]
    return W


def evaluate(X: np.ndarray, g: np.ndarray, lab: pd.DataFrame, n_perm: int):
    verdicts, mets, preds = [], [], []
    for t in config.TARGETS:
        runs = [("all points", None)]
        if t in CENSORED_POINT:
            runs.append((f"without point {CENSORED_POINT[t]}", CENSORED_POINT[t]))
        for run, drop in runs:
            pts = [int(p) for p in np.unique(g) if p in lab.index and p != drop]
            y = lab.loc[pts, f"{t}_mean"].to_numpy(float)
            Ws = {r: fold_weights(X, g, pts, r) for r in ("pca5", "repeat3")}
            obs, p, p_best = family_pvalue(Ws, y, n_perm)
            best = max(obs, key=obs.get)
            verdicts.append({"target": t, "points": run, "best recipe": best, "skill": obs[best],
                             "family_p": p_best, "passed": obs[best] > 0 and p_best < ALPHA})
            for m, W in {"average (baseline)": lopo_weights(np.empty((len(pts), 0))), **Ws}.items():
                yhat = W @ y
                mm = metrics(y, yhat)
                mets.append({"target": t, "points": run, "model": m, "n": len(pts), "RMSE": mm["RMSE"],
                             "MAE": mm["MAE"], "R2": mm["R2"], "skill_vs_average": obs.get(m, 0.0),
                             "p": p.get(m, np.nan)})
                preds += [{"target": t, "points": run, "model": m, "point_id": q, "y_true": a, "y_pred": b}
                          for q, a, b in zip(pts, y, yhat)]
    return pd.DataFrame(verdicts), pd.DataFrame(mets), pd.DataFrame(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--emb-dir", type=Path, default=config.OUTPUTS / "03_embeddings")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "07_few_label_vision")
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()
    root = config.find_data_root(args.data_root)
    print(f"Data folder: {root}")
    path = next((f for f in (args.emb_dir / "emb_dinov3.npz", args.emb_dir / "emb_dinov2.npz")
                 if f.exists()), None)
    if path is None:
        sys.exit(f"No DINO embeddings in {args.emb_dir}: run scripts/03_extract_embeddings.py first")
    print(f"Embeddings: {path}")

    lab, _ = load_full_labels(root / config.LABELS_FULL)
    X, g = capture_embeddings(path)
    missing = sorted(set(lab["point_id"]) - set(g))
    if missing:
        print(f"Note: no usable tiles for points {missing}; they are left out.")
    verdicts, mets, preds = evaluate(X, g, lab.set_index("point_id"), args.n_perm)
    passed = [t for t in config.TARGETS if verdicts.loc[verdicts["target"] == t, "passed"].all()]

    args.out.mkdir(parents=True, exist_ok=True)
    mets.to_csv(args.out / "metrics.csv", index=False)
    preds.to_csv(args.out / "predictions.csv", index=False)
    lines = ["# Few-label vision recipes (leave-one-point-out)", "",
             f"Embeddings: {path.stem[4:]}, {len(X)} captures of {len(np.unique(g))} points.", "",
             f"**Targets that pass every row: {', '.join(passed) or 'none'}**", "",
             verdicts.round(4).to_markdown(index=False), "",
             f"passed = beats guessing the average and family_p < {ALPHA:.4f}. family_p accounts for picking "
             "the better of the two recipes; the threshold is 0.05 divided by the three targets.", "",
             "## All scores", "", mets.round(3).to_markdown(index=False), "",
             "skill_vs_average: 0 = same as guessing the average, 1 = perfect. The same points were already "
             "used in steps 5 and 6, so a pass here still needs new samples to confirm it."]
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
