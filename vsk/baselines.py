"""Baselines and helpers shared by the validation scripts.

Isotropic ordinary kriging (weighted-least-squares isotropic variogram),
leave-one-out kriging with optional linear drift, and prediction for held-out
sets (used by the nested cross-validation).  `_kernel_unit` is looked up in
`vsk.core` at call time so that the Matern patch in the robustness checks takes effect.
"""
import numpy as np
from scipy.linalg import solve
from scipy.optimize import curve_fit
from scipy.spatial import KDTree
from . import core


def r2(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


class Iso:
    def __init__(s, kernel, C0, C, a):
        s.kernel, s.C0, s.C, s.a = kernel, C0, C, a

    def cov_func(s, xi, xj):
        if np.allclose(xi, xj):
            return s.cov_diagonal()
        r = np.hypot(xj[0] - xi[0], xj[1] - xi[1]) / s.a
        return float(s.C * (1 - core._kernel_unit(r, s.kernel)[0]))

    def cov_diagonal(s):
        return float(s.C0 + s.C)


def fit_iso(coords, vals, kernel, nb_=12):
    """Weighted least squares fit of an omnidirectional variogram (nugget, sill, range)."""
    xy = coords[:, :2]
    D = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    iu = np.triu_indices(len(vals), 1)
    h = D[iu]; gm = 0.5 * (vals[:, None] - vals[None, :])[iu] ** 2
    hmax = np.percentile(h, 60); edges = np.linspace(0, hmax, nb_ + 1)
    hb, gb, nbp = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        mk = (h > a) & (h <= b)
        if mk.sum() >= 3:
            hb.append(h[mk].mean()); gb.append(gm[mk].mean()); nbp.append(mk.sum())
    hb, gb, nbp = map(np.array, (hb, gb, nbp)); v = np.var(vals)
    f = lambda hh, C0, C, a: C0 + C * core._kernel_unit(hh / a, kernel)
    best = None
    for a0 in (0.3 * hmax, 0.6 * hmax, hmax):
        try:
            p, _ = curve_fit(f, hb, gb, p0=[0.1 * v, 0.9 * v, a0], sigma=1 / np.sqrt(nbp),
                             bounds=([0, 1e-9, 1e-6 * hmax], [2 * v, 3 * v, 3 * hmax]), maxfev=20000)
            r = np.sum(nbp * (gb - f(hb, *p)) ** 2)
            if best is None or r < best[0]:
                best = (r, p)
        except Exception:
            pass
    return Iso(kernel, *best[1])


def loo(coords, vals, cov_func, diag, k_pp=None, drift=0):
    """Leave-one-out ordinary kriging (k_pp nearest neighbours, or all points if None).
    drift=1 adds a linear drift in (x, y), i.e. universal kriging with fixed covariance."""
    n = len(vals); preds = np.zeros(n); var = np.zeros(n); nfb = 0; nlow = 0
    tree = KDTree(coords[:, :2]); cmean = coords[:, :2].mean(0); cs = coords[:, :2].std(0)
    for i in range(n):
        x0 = coords[i]
        if k_pp is None:
            idx = np.array([j for j in range(n) if j != i])
        else:
            _, idx = tree.query(x0[:2], k=min(k_pp + 1, n)); idx = idx[idx != i][:k_pp]
        m = len(idx)
        if m < 3:
            preds[i] = vals[idx].mean() if m > 0 else vals.mean(); var[i] = diag; nlow += 1; continue
        nb_ = coords[idx]
        K = np.empty((m, m))
        for a in range(m):
            K[a, a] = diag
            for b in range(a + 1, m):
                K[a, b] = K[b, a] = cov_func(nb_[a], nb_[b])
        k0 = np.array([cov_func(nb_[a], x0) for a in range(m)])
        F = np.ones((m, 1)); f0 = np.ones(1)
        if drift == 1:
            F = np.column_stack([np.ones(m), (nb_[:, :2] - cmean) / cs])
            f0 = np.concatenate([[1.0], (x0[:2] - cmean) / cs])
        p = F.shape[1]
        A = np.zeros((m + p, m + p)); A[:m, :m] = K; A[:m, m:] = F; A[m:, :m] = F.T
        rhs = np.concatenate([k0, f0])
        try:
            w = solve(A, rhs, assume_a='sym')
        except Exception:
            w, *_ = np.linalg.lstsq(A, rhs, rcond=None); nfb += 1
        preds[i] = w[:m] @ vals[idx]; var[i] = diag - w[:m] @ k0 - w[m:] @ f0
    return dict(preds=preds, var=var, n_fallback=nfb, n_lt3=nlow)


def predict_set(trc, trv, tec, cov, diag, k_pp):
    """Ordinary kriging predictions at `tec` from training data (nearest k_pp or all)."""
    tree = KDTree(trc[:, :2]); out = np.zeros(len(tec)); n = len(trv)
    for t, x0 in enumerate(tec):
        if k_pp is None:
            idx = np.arange(n)
        else:
            _, idx = tree.query(x0[:2], k=min(k_pp, n))
        idx = np.atleast_1d(idx); m = len(idx); nb_ = trc[idx]
        K = np.empty((m, m))
        for a in range(m):
            K[a, a] = diag
            for b in range(a + 1, m):
                K[a, b] = K[b, a] = cov(nb_[a], nb_[b])
        k0 = np.array([cov(nb_[a], x0) for a in range(m)])
        A = np.zeros((m + 1, m + 1)); A[:m, :m] = K; A[:m, m] = 1; A[m, :m] = 1
        rhs = np.concatenate([k0, [1.0]])
        try:
            w = solve(A, rhs, assume_a='sym')
        except Exception:
            w, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        out[t] = w[:m] @ trv[idx]
    return out
