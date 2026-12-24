"""Tools for getting the most out of 15 labelled points without fooling ourselves.

Three ideas:
  * label_reliability: the two lab replicates of each point show how noisy the labels are,
    which limits the R2 that ANY model can reach against them.
  * lopo_weights: a ridge with a fixed penalty is linear in y, so its leave-one-point-out
    predictions are W @ y. Thousands of label shuffles then cost one matrix product.
  * family_pvalue: compares the best of several models with the best of the same models on
    shuffled labels, so trying more than one model is paid for.
"""
from __future__ import annotations

import numpy as np


def label_reliability(rep1, rep2, n_boot: int = 4000, seed: int = 0) -> dict:
    """Share of the variance of the point means that is real difference between points.

    One-way random-effects ANOVA with two replicates: 1 - MS_within / MS_between. A value
    at or below 0 means replicates of one point differ as much as different points do.
    Capped at 0, it is roughly the best R2 a perfect model could reach on these labels.
    """
    a, b = np.asarray(rep1, float), np.asarray(rep2, float)

    def rel(a, b):
        between = 2 * np.var((a + b) / 2, ddof=1)
        within = np.mean((a - b) ** 2) / 2
        return 1 - within / between if between > 0 else np.nan

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    boot = [rel(a[i], b[i]) for i in idx]
    return {"n_points": len(a),
            "sd_between_point_means": float(np.std((a + b) / 2, ddof=1)),
            "noise_sd_of_mean": float(np.sqrt(np.mean((a - b) ** 2) / 4)),
            "reliability": float(rel(a, b)),
            "reliability_lo": float(np.nanpercentile(boot, 2.5)),
            "reliability_hi": float(np.nanpercentile(boot, 97.5))}


def lopo_weights(X: np.ndarray, shrink: float = 1.0) -> np.ndarray:
    """W such that W @ y are the leave-one-point-out predictions of a ridge regression.

    X has one row per point. Scaling uses the training points of each fold only. The
    penalty is shrink * n_train, fixed in advance: with one feature and shrink = 1 the
    slope is half the least-squares slope. X with zero columns gives the training mean.
    """
    X = np.asarray(X, float)
    n = len(X)
    W = np.zeros((n, n))
    for i in range(n):
        tr = np.arange(n) != i
        w = np.full(n - 1, 1 / (n - 1))
        if X.shape[1]:
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            Z, z = (X[tr] - mu) / sd, (X[i] - mu) / sd
            A = Z.T @ Z + shrink * (n - 1) * np.eye(X.shape[1])
            w = w + z @ np.linalg.solve(A, Z.T)       # Z is centred, so y needs no centring
        W[i, tr] = w
    return W


def skill(W: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 - SSE(model) / SSE(training-mean prediction), both leave-one-point-out.

    0 = no better than guessing the average, 1 = perfect. y: (n,) or (n, n_shuffles).
    """
    n = len(y)
    base = (y.sum(0) - y) / (n - 1)
    return 1 - ((W @ y - y) ** 2).sum(0) / ((base - y) ** 2).sum(0)


def family_pvalue(Ws: dict[str, np.ndarray], y: np.ndarray, n_perm: int = 10000,
                  seed: int = 0) -> tuple[dict[str, float], dict[str, float], float]:
    """Skill per model, p-value per model, and one p-value for the best of the family."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    Y = rng.permuted(np.tile(y[:, None], (1, n_perm)), axis=0)
    obs = {k: float(skill(W, y)) for k, W in Ws.items()}
    null = {k: skill(W, Y) for k, W in Ws.items()}
    p = {k: float((np.sum(null[k] >= obs[k]) + 1) / (n_perm + 1)) for k in Ws}
    best_null = np.max(np.stack(list(null.values())), axis=0)
    p_best = float((np.sum(best_null >= max(obs.values())) + 1) / (n_perm + 1))
    return obs, p, p_best
