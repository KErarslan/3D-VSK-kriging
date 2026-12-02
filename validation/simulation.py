"""Controlled simulation: Gaussian random fields with known geometric anisotropy.

Design (as in the manuscript): 2 domain sizes (S: 600 x 900, L: 1500 x 2250 m; practical range 600 m),
anisotropy ratio 1 or 3 (orientation 30 deg), n = 40 or 150 training points, nugget fraction 0.1 or 0.4,
exponential kernel, 150 test points.  Each field is fitted by all formulations, the reference and isotropic OK.
Full design = 14 repetitions x 16 cells = 224 fields (about 35 min on two cores); quick = 2 repetitions.
"""
import itertools, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.linalg import cholesky, solve
from scipy.spatial import KDTree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vsk import core
from vsk.baselines import fit_iso
warnings.filterwarnings('ignore')

SCALES = {'S': (600.0, 900.0), 'L': (1500.0, 2250.0)}; A_GEO = 600.0; TH0 = 30.0; M_TEST = 150; KERN = 'exponential'
CFGS = list(itertools.product(('S', 'L'), (1.0, 3.0), (40, 150), (0.1, 0.4)))


def make_cov(ratio, nug):
    amaj = A_GEO * np.sqrt(ratio); amin = A_GEO / np.sqrt(ratio); th = np.radians(TH0)
    def C(P, Q):
        dx = Q[:, None, 0] - P[None, :, 0]; dy = Q[:, None, 1] - P[None, :, 1]
        xr = dx * np.cos(th) + dy * np.sin(th); yr = -dx * np.sin(th) + dy * np.cos(th)
        r = np.sqrt((xr / amaj) ** 2 + (yr / amin) ** 2)
        return (1 - nug) * (1 - core._kernel_unit(r.ravel(), KERN).reshape(r.shape))
    return C


def krige(coords, vals, pts, cov, diag, k=20):
    tree = KDTree(coords[:, :2]); out = np.zeros(len(pts)); v = np.zeros(len(pts))
    for i, x0 in enumerate(pts):
        _, idx = tree.query(x0[:2], k=min(k, len(vals))); nb_ = coords[idx]; m = len(idx)
        K = np.empty((m, m))
        for a in range(m):
            K[a, a] = diag
            for b in range(a + 1, m): K[a, b] = K[b, a] = cov(nb_[a], nb_[b])
        k0 = np.array([cov(nb_[a], x0) for a in range(m)])
        A = np.zeros((m + 1, m + 1)); A[:m, :m] = K; A[:m, m] = 1; A[m, :m] = 1
        w = solve(A, np.concatenate([k0, [1]]), assume_a='sym'); out[i] = w[:m] @ vals[idx]; v[i] = diag - w[:m] @ k0 - w[m]
    return out, v


def _field(ratio, n, nug, rep, scale):
    W, H = SCALES[scale]
    rs = np.random.default_rng(10_000 * rep + int(100 * nug) + 7 * n + int(10 * ratio) + (0 if scale == 'S' else 555))
    N = n + M_TEST; P = np.column_stack([rs.uniform(0, W, N), rs.uniform(0, H, N), np.full(N, 1000.0)])
    Cm = make_cov(ratio, nug)(P, P) + nug * np.eye(N) + 1e-9 * np.eye(N)
    y = cholesky(Cm, lower=True) @ rs.standard_normal(N)
    return P[:n], P[n:], y[:n], y[n:]


def one_rep(job):
    (scale, ratio, n, nug), rep = job
    tr, te, ytr, yte = _field(ratio, n, nug, rep, scale)
    ev = core.GenericEmpiricalVariogram(core.GenericFieldData(tr, ytr)); ev.compute_all(); ev.fit_all()
    models, tfit = {}, {}
    models['Reference'] = core.OldVSKHeuristic(ev, kernel=KERN)
    t = time.time(); models['Isotropic OK'] = fit_iso(tr, ytr, KERN); tfit['Isotropic OK'] = time.time() - t
    for fm, mk, nr in (('3D-VSK-Elliptical', lambda: core.TrueEllipticalAnisotropic(ev, kernel=KERN), 10), ('Nested-LMR', lambda: core.NestedLMR(ev, kernel=KERN), 10),
                       ('CZM', lambda: core.ContinuousZonalMixture(ev, K=1, kernel=KERN), 10), ('KernelSum', lambda: core.KernelSumMixture(ev, J=4, kernel=KERN), 6)):
        m = mk(); t = time.time()
        try:
            if fm == 'CZM': m.fit(n_restarts=nr, seed=42, bound=5.0)
            else: m.fit(n_restarts=nr, seed=42)
        except Exception:
            continue
        tfit[fm] = time.time() - t; models[fm] = m
    # oracle: kriging with the true covariance
    Cf = make_cov(ratio, nug)
    class Truth:
        def cov_func(s, xi, xj): return 1.0 if np.allclose(xi, xj) else float(Cf(xi[None, :], xj[None, :])[0, 0])
    models['Oracle (true covariance)'] = Truth()
    sst = np.sum((yte - yte.mean()) ** 2); rows = []
    for fm, m in models.items():
        diag = 1.0 if fm.startswith('Oracle') else m.cov_diagonal()
        p, v = krige(tr, ytr, te, m.cov_func, diag); e = yte - p; z = e / np.sqrt(np.clip(v, 1e-9, None))
        rows.append(dict(scale=scale, ratio=ratio, n=n, nug=nug, rep=rep, model=fm, R2=1 - np.sum(e ** 2) / sst, RMSE=np.sqrt(np.mean(e ** 2)),
                         MSDR=np.mean(z ** 2), cover95=np.mean(np.abs(z) < 1.96), fit_s=tfit.get(fm, 0.0)))
    return rows


def run(reps=14, n_jobs=2, out_csv=None):
    jobs = [(c, r) for r in range(reps) for c in CFGS]
    t0 = time.time(); print(f'  simulation: {len(jobs)} fields, {n_jobs} worker(s)', flush=True)
    if n_jobs > 1:
        from multiprocessing import Pool
        with Pool(n_jobs) as pool: res = pool.map(one_rep, jobs, chunksize=1)
    else:
        res = [one_rep(j) for j in jobs]
    S = pd.DataFrame([r for rows in res for r in rows])
    print(f'  simulation done in {time.time()-t0:.0f} s', flush=True)
    if out_csv: S.to_csv(out_csv, index=False)
    return S


def summarize(S, catastrophic_r2=-1.0, B=3000, seed=3):
    """Median RMSE relative to the oracle, share of catastrophic fits (R2 below catastrophic_r2),
    and paired bootstrap of the RMSE ratio against isotropic OK pooled within domain x ratio.
    The last table (sim_vs_iso.csv) has one row per model, the oracle included: pct_rmse_vs_iso is the geometric-mean
    RMSE ratio (Table 7 body), median_pct the median ratio (Table 7 reference row, because of catastrophic runs)."""
    O = S[S.model.str.startswith('Oracle')][['scale', 'ratio', 'n', 'nug', 'rep', 'RMSE']].rename(columns={'RMSE': 'RMSE_or'})
    M = S[~S.model.str.startswith('Oracle')].merge(O, on=['scale', 'ratio', 'n', 'nug', 'rep']); M['gap'] = M.RMSE / M.RMSE_or
    gap = M.pivot_table(index=['scale', 'ratio', 'n', 'nug'], columns='model', values='gap', aggfunc='median')
    cat = M.assign(cat=M.R2 < catastrophic_r2).pivot_table(index=['scale', 'ratio'], columns='model', values='cat', aggfunc='mean') * 100
    rg = np.random.default_rng(seed); out = []
    for (sc, ratio), g_ in S.groupby(['scale', 'ratio']):          # oracle rows included
        piv = g_.pivot_table(index=['n', 'nug', 'rep'], columns='model', values='RMSE')
        for m in piv.columns:
            if m == 'Isotropic OK': continue
            d = np.log(piv[m] / piv['Isotropic OK']).values
            bs = [rg.choice(d, len(d)).mean() for _ in range(B)]
            out.append(dict(scale=sc, ratio=ratio, model=m, pct_rmse_vs_iso=100 * (np.exp(d.mean()) - 1), lo=100 * (np.exp(np.percentile(bs, 2.5)) - 1),
                            hi=100 * (np.exp(np.percentile(bs, 97.5)) - 1), median_pct=100 * (np.exp(np.median(d)) - 1),
                            wins=(d < 0).mean(), N=len(d)))
    oracle_gain = pd.DataFrame(out)
    return gap, cat, oracle_gain
