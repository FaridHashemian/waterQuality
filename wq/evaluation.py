"""Leave-one-point-out (LOPO) evaluation shared by every model.

Rules that keep the comparison honest with 15 labelled points:
  * Rows can be captures or tiles, but every row carries its point_id. Each fold
    holds out ALL rows of one point, so no pixels of a test point are seen in training.
  * Hyperparameters are tuned only inside the training points (inner grouped CV).
  * A model's prediction for a point is the mean of its predictions for that point's rows.
  * Metrics are computed on the 15 point-level predictions, never on rows.
  * Bootstrap CIs resample points; the permutation test shuffles labels between points.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GridSearchCV, GroupKFold


def inner_cv(n_groups: int) -> GroupKFold:
    return GroupKFold(n_splits=max(2, min(5, n_groups)))


def lopo_predict(make_model: Callable, X: np.ndarray, y_point: pd.Series, groups: np.ndarray,
                 y_transform=None) -> pd.Series:
    """Point-level LOPO predictions. y_point: label per point_id. X rows align with groups."""
    y_rows = y_point.loc[groups].to_numpy(dtype=float)
    fwd, inv = y_transform or (lambda v: v, lambda v: v)
    preds = {}
    for p in np.unique(groups):
        tr, te = groups != p, groups == p
        model = make_model()
        if isinstance(model, GridSearchCV):
            model.cv = inner_cv(len(np.unique(groups[tr])))
            model.fit(X[tr], fwd(y_rows[tr]), groups=groups[tr])
        else:
            model.fit(X[tr], fwd(y_rows[tr]))
        preds[p] = float(np.mean(inv(model.predict(X[te]))))
    return pd.Series(preds, name="y_pred")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    sse, sst = np.sum(err ** 2), np.sum((y_true - y_true.mean()) ** 2)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sd = float(y_true.std())
    return {
        "RMSE": rmse,
        "MSE": float(np.mean(err ** 2)),
        "MAE": float(np.mean(np.abs(err))),
        "R2": float(1 - sse / sst) if sst > 0 else np.nan,       # out-of-sample (Q2); can be < 0
        "NRMSE_sd": rmse / sd if sd > 0 else np.nan,             # < 1 means better than the mean
        "bias": float(err.mean()),
        "pearson_r": float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 0 else np.nan,
        "spearman_rho": float(stats.spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 0 else np.nan,
    }


def bootstrap_ci(y_true, y_pred, n: int = 2000, seed: int = 0) -> dict:
    """95% percentile CIs of RMSE, MAE and R2, resampling points."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    k = len(y_true)
    out = {"RMSE": [], "MAE": [], "R2": []}
    for _ in range(n):
        i = rng.integers(0, k, k)
        if np.std(y_true[i]) == 0:
            continue
        m = metrics(y_true[i], y_pred[i])
        for key in out:
            out[key].append(m[key])
    return {f"{key}_ci_lo": float(np.percentile(v, 2.5)) for key, v in out.items()} | \
           {f"{key}_ci_hi": float(np.percentile(v, 97.5)) for key, v in out.items()}


def permutation_pvalue(make_model, X, y_point: pd.Series, groups, observed_rmse: float,
                       n_perm: int, seed: int = 0, y_transform=None) -> float:
    """P(RMSE with shuffled point labels <= observed RMSE). Re-runs the full LOPO each time."""
    if n_perm <= 0:
        return np.nan
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        y_perm = pd.Series(rng.permutation(y_point.to_numpy()), index=y_point.index)
        pred = lopo_predict(make_model, X, y_perm, groups, y_transform)
        rmse = np.sqrt(np.mean((pred.to_numpy() - y_perm.loc[pred.index].to_numpy()) ** 2))
        hits += rmse <= observed_rmse
    return (hits + 1) / (n_perm + 1)
