"""Prediction heads for tile embeddings, scored with whole points held out.

Every head gets a label matrix Y (n_points, 1 + n_shuffles): column 0 holds the real labels, the
others shuffled ones. All heads predict every column, so the best real score can be compared
with the best score the same search finds on shuffled labels.

Point heads see one average embedding per point:
    ridge5    5 principal components + ridge
    ridge     ridge on 32 components
    knn3      average of the 3 most similar points
    gp        Gaussian process mean (RBF kernel, fixed noise)
    svr       support vector regression (RBF)
    pls2      partial least squares, 2 components
Tile heads are trained on every tile (each point has the same total weight) and average
their predictions over the tiles of the held-out point:
    tile_ridge, tile_knn50, tile_gp, tile_trees (100 extremely randomised trees),
    tile_mlp (small neural network, on the GPU if there is one)

Settings are fixed, not tuned. Components and scaling are refitted on the training points of
each fold. The only step that sees the held-out tiles is a first compression to 256
numbers, which uses no labels.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

LINEAR_HEADS = ("ridge5", "ridge", "knn3", "gp", "tile_ridge", "tile_knn50", "tile_gp", "tile_trees")
CPU_HEADS = (*LINEAR_HEADS, "pls2", "svr")
HEADS = (*CPU_HEADS, "tile_mlp")
N_PRE, N_PC, TILE_K, N_TREES = 256, 32, 50, 100
MLP = {"hidden": 32, "steps": 200, "tiles_per_point": 6, "lr": 0.01, "decay": 0.01}


def compress(emb: np.ndarray, k: int = N_PRE) -> np.ndarray:
    """Unit-length tile vectors rotated to their k main directions (label-free)."""
    X = emb.astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X -= X.mean(0)
    if X.shape[1] <= X.shape[0]:
        w, V = np.linalg.eigh(X.T @ X)
        return X @ V[:, ::-1][:, :k]
    w, U = np.linalg.eigh(X @ X.T)
    return (U * np.sqrt(np.clip(w, 0, None)))[:, ::-1][:, :k]


def point_means(Z, g, c, pts):
    """Average tiles within each photo, then photos within each point."""
    return np.stack([np.mean([Z[(g == p) & (c == k)].mean(0) for k in np.unique(c[g == p])], 0) for p in pts])


def fold_pca(Z, train):
    mu = Z[train].mean(0)
    A = Z[train] - mu
    w, V = np.linalg.eigh(A.T @ A / len(A))
    k = min(N_PC, V.shape[1])
    V = V[:, ::-1][:, :k]
    return (Z - mu) @ V


def _kernel_weights(K, kx, lam, sw=None):
    """Weights on the training labels of kernel ridge with a (weighted) mean as intercept."""
    n = len(K)
    sw = np.full(n, 1 / n) if sw is None else sw
    A = K + np.diag(lam / (sw * n))
    a = np.linalg.solve(A, kx)
    return a + (1 - a.sum()) * sw


def _rbf(A, B, scale2):
    return np.exp(-cdist(A, B, "sqeuclidean") / (2 * scale2))


def linear_fold(Z, g, c, pts, i, seed=0) -> dict[str, np.ndarray]:
    """For held-out point i: head -> weights on the labels of the other points (0 at i)."""
    n = len(pts)
    tr_p = np.arange(n) != i
    tr, te = np.isin(g, np.asarray(pts)[tr_p]), g == pts[i]
    P = fold_pca(Z, tr)
    M = point_means(P, g, c, pts)
    X, x = M[tr_p], M[i]
    m = n - 1
    out = {}

    def put(head, w):
        out[head] = np.insert(w, i, 0.0)

    from .smalldata import lopo_weights
    order = np.r_[i, np.flatnonzero(tr_p)]               # held-out point first
    out5 = lopo_weights(M[order][:, :5], 1.0)[0]
    w = np.zeros(n); w[order] = out5
    out["ridge5"] = w
    mu = X.mean(0)
    Xc, xc = X - mu, x - mu
    K = Xc @ Xc.T
    put("ridge", _kernel_weights(K, Xc @ xc, np.trace(K) / m))
    sim = (Xc @ xc) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(xc) + 1e-12)
    w = np.zeros(m); w[np.argsort(-sim)[:3]] = 1 / 3
    put("knn3", w)
    D2 = cdist(X, X, "sqeuclidean")
    s2 = np.median(D2[np.triu_indices(m, 1)]) + 1e-12
    put("gp", _kernel_weights(_rbf(X, X, s2), _rbf(X, x[None], s2)[:, 0], 0.5))

    # tile heads: labels are constant within a point, so tile weights add up per point
    T, t = P[tr], P[te]
    own = np.searchsorted(np.asarray(pts)[tr_p], g[tr])
    B = np.eye(m)[own]                                   # tile -> point
    count = B.sum(0)
    sw = 1 / (m * count[own])
    tm = sw @ T
    Tc = T - tm
    C = (Tc * sw[:, None]).T @ Tc
    lam = np.trace(C) / len(C)
    a = np.linalg.solve(C + lam * np.eye(len(C)), t.mean(0) - tm)
    put("tile_ridge", ((1 + Tc @ a) * sw) @ B)
    Tn = Tc / (np.linalg.norm(Tc, axis=1, keepdims=True) + 1e-12)
    tn = (t - tm) / (np.linalg.norm(t - tm, axis=1, keepdims=True) + 1e-12)
    k = min(TILE_K, len(T))
    near = np.argpartition(-(tn @ Tn.T), k - 1, axis=1)[:, :k]
    v = np.stack([np.bincount(own[r], 1 / count[own[r]], minlength=m) for r in near])
    put("tile_knn50", (v / v.sum(1, keepdims=True)).mean(0))
    rng = np.random.default_rng(seed + i)
    sub = rng.choice(len(T), min(400, len(T)), replace=False)
    d = cdist(T[sub], T[sub], "sqeuclidean")
    s2t = np.median(d[np.triu_indices(len(sub), 1)]) + 1e-12
    # Averaging the kernel over the tiles of a point gives the exact GP when each point has
    # one label with shared noise, and needs only an m x m solve.
    Kt = np.empty((m, m)); kt = np.empty(m)
    idx = [np.flatnonzero(own == q) for q in range(m)]
    KK = _rbf(T, T, s2t)
    Kb = np.stack([KK[ix].mean(0) for ix in idx])
    for q, ix in enumerate(idx):
        Kt[:, q] = Kb[:, ix].mean(1)
    kt = _rbf(T, t, s2t).mean(1)
    kt = np.array([kt[ix].mean() for ix in idx])
    put("tile_gp", _kernel_weights((Kt + Kt.T) / 2, kt, 0.5 * np.trace(Kt) / m))

    from sklearn.ensemble import RandomTreesEmbedding
    rt = RandomTreesEmbedding(N_TREES, max_depth=6, random_state=seed).fit(T)
    lt, lx = rt.apply(T), rt.apply(t)
    v = np.zeros(m)
    for j in range(N_TREES):
        leaf = np.zeros((max(lt[:, j].max(), lx[:, j].max()) + 1, m))
        np.add.at(leaf, (lt[:, j], own), 1 / count[own])
        s = leaf[lx[:, j]]
        tot = s.sum(1, keepdims=True)
        v += np.where(tot > 0, s / np.where(tot > 0, tot, 1), 1 / m).mean(0)
    put("tile_trees", v / N_TREES)
    return out


def linear_weights(Z, g, c, pts) -> dict[str, np.ndarray]:
    folds = [linear_fold(Z, g, c, pts, i) for i in range(len(pts))]
    return {h: np.stack([f[h] for f in folds]) for h in LINEAR_HEADS}


def pls_predict(X, x, Y, k=2):
    """PLS1 for every column of Y at once. X (n,d), Y (n,m) -> (m,)."""
    mu, ym = X.mean(0), Y.mean(0)
    R = Y - ym
    m = Y.shape[1]
    E = np.broadcast_to(X - mu, (m, *X.shape)).copy()    # deflated X per column
    e = np.broadcast_to(x - mu, (m, X.shape[1])).copy()
    pred = ym.copy()
    for _ in range(k):
        w = np.einsum("mnd,nm->md", E, R)
        w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-12
        t = np.einsum("mnd,md->mn", E, w)
        tt = (t ** 2).sum(1) + 1e-12
        p = np.einsum("mnd,mn->md", E, t) / tt[:, None]
        q = np.einsum("nm,mn->m", R, t) / tt
        tx = (e * w).sum(1)
        pred += q * tx
        E -= t[:, :, None] * p[:, None, :]
        e -= tx[:, None] * p
        R = R - (q[:, None] * t).T
    return pred


def nonlinear_predict(Z, g, c, pts, Y) -> dict[str, np.ndarray]:
    from sklearn.svm import SVR
    n = len(pts)
    out = {h: np.empty_like(Y) for h in ("pls2", "svr")}
    for i in range(n):
        tr_p = np.arange(n) != i
        P = fold_pca(Z, np.isin(g, np.asarray(pts)[tr_p]))
        M = point_means(P, g, c, pts)
        X, x, Yt = M[tr_p], M[i], Y[tr_p]
        out["pls2"][i] = pls_predict(X, x, Yt)
        D2 = cdist(X, X, "sqeuclidean")
        s2 = np.median(D2[np.triu_indices(n - 1, 1)]) + 1e-12
        K, kx = _rbf(X, X, s2), _rbf(x[None], X, s2)
        mu, sd = Yt.mean(0), Yt.std(0) + 1e-12
        S = (Yt - mu) / sd
        svr = SVR(kernel="precomputed", C=1.0, epsilon=0.1)
        out["svr"][i] = [svr.fit(K, S[:, j]).predict(kx)[0] for j in range(Y.shape[1])]
        out["svr"][i] = out["svr"][i] * sd + mu
    return out


def mlp_predict(Z, g, pts, Y, device: str, seed: int = 0) -> np.ndarray:
    """One small network per column of Y, all trained side by side."""
    import torch
    n, m, h = len(pts), Y.shape[1], MLP["hidden"]
    out = np.empty_like(Y)
    for i in range(n):
        tr_p = np.flatnonzero(np.arange(n) != i)
        tr = np.isin(g, np.asarray(pts)[tr_p])
        P = fold_pca(Z, tr)
        P = (P - P[tr].mean(0)) / P[tr].std(0).max()     # one scale: keeps small components small
        X = torch.tensor(P, dtype=torch.float32, device=device)
        Yt = Y[tr_p]
        mu, sd = Yt.mean(0), Yt.std(0) + 1e-12
        S = torch.tensor(((Yt - mu) / sd).T, dtype=torch.float32, device=device)       # (m, points)
        pools = [torch.tensor(np.flatnonzero(g == pts[q]), device=device) for q in tr_p]
        gen = torch.Generator().manual_seed(seed + i)
        d, k = X.shape[1], MLP["tiles_per_point"]
        # every network starts from the same weights, so columns differ only in their labels
        W1 = (torch.randn(1, d, h, generator=gen) / d ** 0.5).to(device).repeat(m, 1, 1).requires_grad_()
        b1 = torch.zeros(m, 1, h, device=device, requires_grad=True)
        W2 = torch.zeros(m, h, 1, device=device, requires_grad=True)
        opt = torch.optim.AdamW([W1, b1, W2], lr=MLP["lr"], weight_decay=MLP["decay"])
        target = S.repeat_interleave(k, 1)
        for _ in range(MLP["steps"]):
            idx = torch.cat([p[torch.randint(len(p), (k,), generator=gen).to(device)] for p in pools])
            pred = (torch.nn.functional.gelu(X[idx][None] @ W1 + b1) @ W2)[..., 0]
            loss = ((pred - target) ** 2).mean(1).sum()  # sum over networks: independent gradients
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            x = X[torch.tensor(np.flatnonzero(g == pts[i]), device=device)]
            p = (torch.nn.functional.gelu(x[None] @ W1 + b1) @ W2)[..., 0].mean(1)
        out[i] = p.cpu().numpy() * sd + mu
    return out
