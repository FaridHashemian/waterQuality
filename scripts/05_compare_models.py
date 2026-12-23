"""Step 5: compare linear, machine-learning, deep-learning and DINOv3 models on the same folds.

Every model is scored with leave-one-point-out (LOPO) CV over the 15 sample points
(see wq/evaluation.py). Inputs come from the earlier steps:
    outputs/02_features/features_by_capture.csv   hand-made spectral features (step 2)
    outputs/03_embeddings/emb_*.npz                frozen ResNet / DINOv3 embeddings (step 3)
    outputs/04_finetune/predictions_*.csv          fine-tuned CNN predictions (step 4, optional)

Model families
    Baseline       mean of training points (every model must beat this)
    Linear         simple linear regression on one band/ratio; best single feature picked
                   inside the fold; ridge; PLS
    ML             random forest, gradient boosting, SVR, Gaussian process
    Deep learning  ResNet-50 ImageNet embeddings + ridge / SVR; fine-tuned ResNet (step 4)
    DINOv3         DINOv3 embeddings + ridge (linear probe), k-NN (DINO's own evaluation), SVR

Usage:
    python scripts/05_compare_models.py
    python scripts/05_compare_models.py --n-perm 500 --exclude-points 15

Writes outputs/05_compare/ :
    metrics.csv         one row per model x target: RMSE, MSE, MAE, R2, NRMSE, bias, r, rho,
                        bootstrap 95% CIs, permutation p-value
    predictions.csv     LOPO prediction for every point, model and target
    results.md          ranked tables per target
    rmse_by_model.png   RMSE with 95% CI per model, per target
    pred_vs_obs.png     predicted vs observed for the baseline and best model of each family
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVR
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                    # noqa: E402
from wq.evaluation import bootstrap_ci, lopo_predict, metrics, permutation_pvalue  # noqa: E402
from wq.labels import load_average_labels                                # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
FAMILY_COLORS = {"Baseline": "#8d99ae", "Linear": "#457b9d", "ML": "#2a9d8f",
                 "Deep learning": "#e76f51", "DINOv3": "#9b5de5"}

# A small physically motivated feature set (5 m window around the point)
EXPERT = ["w5m_R_median", "w5m_G_median", "w5m_RE_median", "w5m_NIR_median",
          "w5m_R_over_G", "w5m_NIR_over_R", "w5m_NDTI", "w5m_NDCI", "w5m_brightness",
          "rgb_w5m_chroma_r", "rgb_w5m_chroma_g", "rgb_w5m_hue_mean"]
SINGLE_RED = "w5m_R_median"           # red-band simple linear regression (classic turbidity baseline)
SINGLE_RATIO = "w5m_R_over_G"         # red/green ratio simple linear regression
CACHE = Memory(tempfile.mkdtemp(prefix="wq_cache_"), verbose=0)
SLOW = {"Random forest", "Gradient boosting", "Gaussian process (expert)"}


class BestSingleFeatureLR(BaseEstimator, RegressorMixin):
    """Simple linear regression on the one feature most correlated with y in the TRAINING
    rows. The choice is remade in every fold, so it does not peek at the test point."""

    def fit(self, X, y):
        X = np.asarray(X, float)
        r = [abs(np.corrcoef(X[:, j], y)[0, 1]) if np.std(X[:, j]) > 0 else 0 for j in range(X.shape[1])]
        self.j_ = int(np.nanargmax(r))
        self.lr_ = LinearRegression().fit(X[:, [self.j_]], y)
        return self

    def predict(self, X):
        return self.lr_.predict(np.asarray(X, float)[:, [self.j_]])


def imp_scale(*steps):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *steps)


def grid(est, params):
    return lambda: GridSearchCV(est, params, scoring="neg_root_mean_squared_error")


def tabular_models(all_cols, expert_cols):
    """name -> (family, columns, factory)."""
    return {
        "Mean (baseline)": ("Baseline", expert_cols, lambda: DummyRegressor()),
        "Linear: red band": ("Linear", [SINGLE_RED], lambda: imp_scale(LinearRegression())),
        "Linear: R/G ratio": ("Linear", [SINGLE_RATIO], lambda: imp_scale(LinearRegression())),
        "Linear: best single feature": ("Linear", all_cols, lambda: imp_scale(BestSingleFeatureLR())),
        "Ridge (expert features)": ("Linear", expert_cols, grid(imp_scale(Ridge()),
                                    {"ridge__alpha": np.logspace(-2, 3, 11)})),
        "Ridge (all features)": ("Linear", all_cols, grid(imp_scale(Ridge()),
                                 {"ridge__alpha": np.logspace(-1, 4, 11)})),
        "PLS (all features)": ("Linear", all_cols, grid(imp_scale(PLSRegression(scale=False)),
                               {"plsregression__n_components": [1, 2, 3]})),
        "Random forest": ("ML", all_cols, grid(make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)),
                          {"randomforestregressor__max_depth": [2, 4, None],
                           "randomforestregressor__min_samples_leaf": [2, 5]})),
        "Gradient boosting": ("ML", all_cols, grid(make_pipeline(SimpleImputer(strategy="median"),
                              GradientBoostingRegressor(random_state=SEED, subsample=0.8)),
                              {"gradientboostingregressor__n_estimators": [50, 150],
                               "gradientboostingregressor__max_depth": [1, 2],
                               "gradientboostingregressor__learning_rate": [0.05]})),
        "SVR (expert features)": ("ML", expert_cols, grid(imp_scale(SVR()),
                                  {"svr__C": [0.3, 1, 10], "svr__epsilon": [0.05, 0.2],
                                   "svr__gamma": ["scale"]})),
        "Gaussian process (expert)": ("ML", expert_cols, lambda: imp_scale(GaussianProcessRegressor(
            ConstantKernel() * RBF(length_scale=np.ones(len(expert_cols))) + WhiteKernel(),
            normalize_y=True, random_state=SEED))),
    }


def embedding_models(family: str, label: str):
    """Models on frozen embeddings. Inputs are L2-normalised, then PCA keeps <=32 dims
    (fit inside the fold), which matters with ~14 training points."""
    def pca_head(*steps):
        # memory= caches the normaliser/scaler/PCA fits, so the grid search over the
        # head's hyperparameters does not redo PCA for every candidate
        return make_pipeline(Normalizer(), StandardScaler(), PCA(n_components=32, random_state=SEED),
                             *steps, memory=CACHE)
    out = {
        f"{label} + ridge": (family, grid(pca_head(Ridge()), {"ridge__alpha": np.logspace(-1, 4, 6)})),
        f"{label} + SVR": (family, grid(pca_head(SVR()), {"svr__C": [0.3, 1, 10],
                                                           "svr__epsilon": [0.05, 0.2]})),
    }
    if family == "DINOv3":
        # DINO's standard k-NN evaluation: cosine neighbours on normalised features
        out[f"{label} + k-NN"] = (family, grid(make_pipeline(Normalizer(), KNeighborsRegressor(
            metric="cosine", weights="distance")), {"kneighborsregressor__n_neighbors": [5, 10, 20, 40]}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--features", type=Path, default=config.OUTPUTS / "02_features" / "features_by_capture.csv")
    ap.add_argument("--emb-dir", type=Path, default=config.OUTPUTS / "03_embeddings")
    ap.add_argument("--finetune-dir", type=Path, default=config.OUTPUTS / "04_finetune")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "05_compare")
    ap.add_argument("--targets", nargs="+", default=config.TARGETS)
    ap.add_argument("--exclude-points", type=int, nargs="*", default=[],
                    help="e.g. 15 (turbidity '<1') or 12 (potassium '>12') for a sensitivity run")
    ap.add_argument("--log-target", action="store_true", help="fit on log1p(y), report on the original scale")
    ap.add_argument("--n-perm", type=int, default=200,
                    help="permutations for fast models (linear, SVR on features); 0 = skip")
    ap.add_argument("--n-perm-slow", type=int, default=0,
                    help="permutations for slow models (forests, boosting, GP, all embedding models); "
                         "each one re-runs the full LOPO, so 100 can take hours")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    args.data_root = config.find_data_root(args.data_root)
    print(f"Data folder: {args.data_root}")
    args.out.mkdir(parents=True, exist_ok=True)
    yt = (np.log1p, np.expm1) if args.log_target else None

    labels = load_average_labels(args.data_root / config.LABELS_AVG).set_index("point_id")
    labels = labels.drop(index=[p for p in args.exclude_points if p in labels.index])

    # ---------------- assemble (name, family, X, groups, factory) for every model
    jobs = []
    if args.features.exists():
        cap = pd.read_csv(args.features)
        cap = cap[(cap["point_on_water"] == True) & cap["point_id"].isin(labels.index)]  # noqa: E712
        all_cols = [c for c in cap.columns if c.startswith(("img_", "w2.5m_", "w5m_", "w10m_", "rgb_"))
                    and not c.endswith("_n_px") and cap[c].notna().mean() > 0.8]
        expert = [c for c in EXPERT if c in cap.columns]
        for name, (fam, cols, fac) in tabular_models(all_cols, expert).items():
            cols = [c for c in cols if c in cap.columns]
            if cols:
                jobs.append((name, fam, cap[cols].to_numpy(float), cap["point_id"].to_numpy(), fac))
        print(f"Tabular: {len(cap)} captures, {len(all_cols)} features, {len(expert)} expert")
    else:
        print(f"!! {args.features} not found: run 02_build_features.py first")

    for f in sorted(args.emb_dir.glob("emb_*.npz")):
        bb = f.stem[4:]
        d = np.load(f)
        keep = np.isin(d["point_id"], labels.index)
        fam = "DINOv3" if bb.startswith("dinov3") else "Deep learning"
        label = {"resnet50": "ResNet-50 (frozen)", "dinov3": "DINOv3 ViT-S/16",
                 "dinov3sat": "DINOv3 ViT-L/16 SAT", "dinov2": "DINOv2 (fallback)"}.get(bb, bb)
        if bb == "dinov2":
            fam = "DINOv3"                 # stands in for DINOv3 if the gated weights were not available
        for name, (fam_, fac) in embedding_models(fam, label).items():
            jobs.append((name, fam_, d["emb"][keep], d["point_id"][keep], fac))
        print(f"Embeddings {bb}: {keep.sum()} tiles, dim {d['emb'].shape[1]}")

    # ---------------- run LOPO for every job and target
    pred_rows, met_rows = [], []
    for t in args.targets:
        y = labels[t]
        for name, fam, X, g, fac in jobs:
            t0 = time.time()
            pred = lopo_predict(fac, X, y, g, yt)
            y_true = y.loc[pred.index].to_numpy()
            m = metrics(y_true, pred.to_numpy())
            m |= bootstrap_ci(y_true, pred.to_numpy(), n=args.n_boot)
            slow = name in SLOW or fam in ("Deep learning", "DINOv3")
            m["perm_p"] = permutation_pvalue(fac, X, y.loc[np.unique(g)], g, m["RMSE"],
                                             args.n_perm_slow if slow else args.n_perm,
                                             seed=SEED, y_transform=yt)
            met_rows.append({"target": t, "model": name, "family": fam, "n_points": len(pred), **m})
            pred_rows += [{"target": t, "model": name, "family": fam, "point_id": int(p),
                           "y_true": y.loc[p], "y_pred": v} for p, v in pred.items()]
            print(f"{t:10s} {name:32s} RMSE {m['RMSE']:.3f}  R2 {m['R2']:+.2f}  "
                  f"p {m['perm_p']:.3f}  ({time.time() - t0:.0f}s)")

    # fine-tuned CNN predictions (no permutation test: it would need 15 x n_perm trainings)
    for f in sorted(args.finetune_dir.glob("predictions_*.csv")):
        ft = pd.read_csv(f)
        ft = ft[ft["point_id"].isin(labels.index) & ft["target"].isin(args.targets)]
        for (t, name), d in ft.groupby(["target", "model"]):
            m = metrics(d["y_true"], d["y_pred"]) | bootstrap_ci(d["y_true"], d["y_pred"], n=args.n_boot)
            met_rows.append({"target": t, "model": name, "family": d["family"].iloc[0],
                             "n_points": len(d), **m, "perm_p": np.nan})
            pred_rows += d[["target", "model", "family", "point_id", "y_true", "y_pred"]].to_dict("records")

    met = pd.DataFrame(met_rows).sort_values(["target", "RMSE"])
    preds = pd.DataFrame(pred_rows)
    met.to_csv(args.out / "metrics.csv", index=False)
    preds.to_csv(args.out / "predictions.csv", index=False)
    write_report(met, args)
    plot_rmse(met, args.out / "rmse_by_model.png")
    plot_pred_obs(met, preds, args.out / "pred_vs_obs.png")
    print(f"\nWrote {args.out.resolve()}")


def write_report(met, args):
    cols = ["model", "family", "RMSE", "RMSE_ci_lo", "RMSE_ci_hi", "MSE", "MAE", "R2",
            "NRMSE_sd", "spearman_rho", "perm_p"]
    lines = ["# Model comparison (leave-one-point-out, point-level metrics)", "",
             f"Excluded points: {args.exclude_points or 'none'}; log target: {args.log_target}; "
             f"permutations: {args.n_perm} (fast models), {args.n_perm_slow} (slow models; NaN = not run)", "",
             "R2 here is out-of-sample (1 - SSE/SST over held-out points) and can be negative. "
             "NRMSE_sd < 1 means the model beats predicting the mean. perm_p is the share of "
             "label shuffles that scored as well, so small is good.", ""]
    for t, d in met.groupby("target"):
        lines += [f"## {t}", "", d[cols].round(3).to_markdown(index=False), ""]
    (args.out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def plot_rmse(met, png):
    targets = list(met["target"].unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 0.35 * met["model"].nunique() + 2),
                             squeeze=False)
    for ax, t in zip(axes[0], targets):
        d = met[met["target"] == t].sort_values("RMSE", ascending=False)
        yy = np.arange(len(d))
        ax.barh(yy, d["RMSE"], color=[FAMILY_COLORS.get(f, "grey") for f in d["family"]])
        ax.errorbar(d["RMSE"], yy, xerr=[d["RMSE"] - d["RMSE_ci_lo"], d["RMSE_ci_hi"] - d["RMSE"]],
                    fmt="none", ecolor="k", lw=0.8, capsize=2)
        base = d.loc[d["family"] == "Baseline", "RMSE"]
        if len(base):
            ax.axvline(base.iloc[0], color="k", ls="--", lw=0.8)
        ax.set_yticks(yy, d["model"], fontsize=7)
        ax.set(title=f"{t}: LOPO RMSE (95% CI)", xlabel="RMSE")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    fig.legend(handles, FAMILY_COLORS.keys(), loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(png, dpi=130)
    plt.close(fig)


def plot_pred_obs(met, preds, png):
    targets = list(met["target"].unique())
    fams = [f for f in FAMILY_COLORS if f in set(met["family"])]
    fig, axes = plt.subplots(len(targets), len(fams), figsize=(3.2 * len(fams), 3.2 * len(targets)),
                             squeeze=False)
    for i, t in enumerate(targets):
        for j, fam in enumerate(fams):
            ax = axes[i, j]
            d = met[(met["target"] == t) & (met["family"] == fam)]
            if d.empty:
                ax.axis("off"); continue
            best = d.sort_values("RMSE").iloc[0]
            p = preds[(preds["target"] == t) & (preds["model"] == best["model"])]
            lo, hi = min(p["y_true"].min(), p["y_pred"].min()), max(p["y_true"].max(), p["y_pred"].max())
            ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
            ax.scatter(p["y_true"], p["y_pred"], color=FAMILY_COLORS[fam], s=22)
            for _, r in p.iterrows():
                ax.annotate(str(int(r["point_id"])), (r["y_true"], r["y_pred"]), fontsize=6)
            ax.set_title(f"{t} | {best['model']}\nRMSE {best['RMSE']:.2f}  R2 {best['R2']:+.2f}", fontsize=8)
            ax.set_xlabel("observed", fontsize=8); ax.set_ylabel("LOPO predicted", fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
