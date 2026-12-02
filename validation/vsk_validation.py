"""Validation checks behind the manuscript's Online Resource 1 and nested-CV / simulation results.

Every function takes the datasets dictionary DS built by `load_datasets` and returns a pandas
DataFrame; `run_validation.py` writes them to CSV.  Nothing here needs the real lignite data:
`load_datasets` uses the Kalgoorlie data embedded in the repository and, for the second case,
either a user-supplied lignite table or the synthetic stand-in in ../data.
Numbers obtained on the synthetic stand-in do NOT reproduce the lignite results of the manuscript.
"""
import copy, itertools, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vsk import core
from vsk.baselines import r2, rmse, fit_iso, loo, predict_set

warnings.filterwarnings('ignore')
KERNELS = ('spherical', 'exponential', 'gaussian')
FORMULATIONS = ('3D-VSK-Elliptical', 'Nested-LMR', 'CZM', 'KernelSum')
REF = 'Reference (3D-VSK-empirical)'
ISO = 'Isotropic OK'
CLS = {
    '3D-VSK-Elliptical': lambda ev, k: core.TrueEllipticalAnisotropic(ev, kernel=k),
    'Nested-LMR': lambda ev, k: core.NestedLMR(ev, kernel=k),
    'CZM': lambda ev, k: core.ContinuousZonalMixture(ev, K=1, kernel=k),
    'KernelSum': lambda ev, k: core.KernelSumMixture(ev, J=4, kernel=k),
}


def _log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- data
def load_datasets(lignite_csv=None, with_lignite=True):
    """Kalgoorlie (n = 20, ln Au) plus, optionally, a two-variable lignite table.
    lignite_csv needs columns x, y, thickness_m, calorific_kcal_kg, coal_top_masl
    (default: the synthetic stand-in in ../data)."""
    kd = core.KalgoorlieData()
    ev = core.EmpiricalVariogram(kd); ev.compute_all(); ev.fit_all()
    DS = {'Kalgoorlie': dict(coords=kd.coords, vals=kd.au_log, k_pp=None, nr=30, ev=ev, kd=kd)}
    if with_lignite:
        path = lignite_csv or os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic_lignite.csv')
        df = pd.read_csv(path)
        c3 = df[['x', 'y']].assign(z=df['coal_top_masl']).values
        for nme, v in (('Thickness', np.sqrt(df['thickness_m'].values)), ('Calorific', df['calorific_kcal_kg'].values)):
            e = core.GenericEmpiricalVariogram(core.GenericFieldData(c3, v)); e.compute_all(); e.fit_all()
            DS[nme] = dict(coords=c3, vals=v, k_pp=20, nr=20, ev=e)
    return DS


def fit_formulation(fm, ev, kernel, nr, nme=None, seed=42):
    m = CLS[fm](ev, kernel)
    if fm == 'KernelSum':
        m.fit(n_restarts=20 if nme == 'Kalgoorlie' else 10, seed=seed)
    elif fm == 'CZM':
        m.fit(n_restarts=nr, seed=seed, bound=5.0)
    else:
        m.fit(n_restarts=nr, seed=seed)
    return m


def eig_stats(C):
    e = np.linalg.eigvalsh(C)
    return e, dict(lmin=e.min(), lmax=e.max(), kappa=(e.max() / e.min()) if e.min() > 1e-12 else np.inf,
                   n_neg=int((e < -1e-10).sum()), psd=bool(e.min() > -1e-10))


def fit_everything(DS):
    """Fit all formulations under three kernels; return (FIT, PSD table).
    Kernel of the four jointly fitted formulations = lowest AICc; reference and isotropic = highest LOO R2."""
    FIT, rows = {}, []
    for nme, D in DS.items():
        t0 = time.time(); coords, vals, ev = D['coords'], D['vals'], D['ev']; cand = {}
        for kern in KERNELS:
            c = {REF: (core.OldVSKHeuristic(ev, kernel=kern), 0.0), ISO: (fit_iso(coords, vals, kern), 0.0)}
            for fm in FORMULATIONS:
                t = time.time(); m = fit_formulation(fm, ev, kern, D['nr'], nme); c[fm] = (m, time.time() - t)
            for fm, (m, tf) in c.items():
                Cm = core.PSDAnalysis.build_matrix(coords, m.cov_func, m.cov_diagonal()); e, st = eig_stats(Cm)
                try: ai = float(m.aicc())
                except Exception: ai = np.nan
                rows.append(dict(dataset=nme, kernel=kern, model=fm, fit_s=tf, aicc=ai, **st))
            cand[kern] = c
        models = {}
        for fm in FORMULATIONS:
            kb = min(KERNELS, key=lambda k: cand[k][fm][0].aicc()); models[fm] = cand[kb][fm][0]
        for lab in (REF, ISO):
            sc = {k: r2(vals, loo(coords, vals, cand[k][lab][0].cov_func, cand[k][lab][0].cov_diagonal(), D['k_pp'])['preds']) for k in KERNELS}
            models[lab] = cand[max(sc, key=sc.get)][lab][0]
        FIT[nme] = models; _log(f'  fitted {nme} in {time.time()-t0:.0f} s')
    return FIT, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- non-nested LOO
def benchmark_loo(DS, FIT, B=4000, seed=0):
    """Non-nested leave-one-out R2 / RMSE with a paired-resampling bootstrap CI of R2 (and of the
    difference to isotropic OK), MSDR and 95% interval coverage."""
    rg = np.random.default_rng(seed); rows = []; PR = {}
    for nme, D in DS.items():
        y = D['vals']; n = len(y); idx = rg.integers(0, n, (B, n)); PR[nme] = {}
        for lab, m in FIT[nme].items():
            L = loo(D['coords'], y, m.cov_func, m.cov_diagonal(), D['k_pp']); PR[nme][lab] = L['preds']
        for lab, m in FIT[nme].items():
            p = PR[nme][lab]; L = loo(D['coords'], y, m.cov_func, m.cov_diagonal(), D['k_pp'])
            z = (y - p) / np.sqrt(np.clip(L['var'], 1e-9, None))
            bs = np.array([r2(y[i], p[i]) for i in idx]); dbs = bs - np.array([r2(y[i], PR[nme][ISO][i]) for i in idx])
            rows.append(dict(dataset=nme, model=lab, kernel=getattr(m, 'kernel', ''), R2=r2(y, p), R2_lo=np.percentile(bs, 2.5), R2_hi=np.percentile(bs, 97.5),
                             dR2_vs_iso_lo=np.percentile(dbs, 2.5), dR2_vs_iso_hi=np.percentile(dbs, 97.5), RMSE=rmse(y, p),
                             MSDR=float(np.mean(z ** 2)), cover95=float(np.mean(np.abs(z) < 1.96)), n_fallback=L['n_fallback']))
        _log(f'  non-nested LOO {nme} done')
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- nested CV
def nested_cv(DS, FIT, folds=None, seed=7):
    """Cross-validation in which every variogram parameter (empirical variogram, directional fits,
    formulation parameters, isotropic fit) is refitted inside each training fold.
    Kernels are held at the full-data choice.  folds: dict dataset -> number of folds
    (default: leave-one-out for Kalgoorlie, 10-fold otherwise)."""
    rows = []
    for nme, D in DS.items():
        coords, vals = D['coords'], D['vals']; n = len(vals); kpp = D['k_pp']
        k = (folds or {}).get(nme, n if nme == 'Kalgoorlie' else 10)
        perm = np.random.default_rng(seed).permutation(n); fl = np.array_split(perm, k)
        P = {lab: np.full(n, np.nan) for lab in list(FORMULATIONS) + [REF, ISO]}
        t0 = time.time()
        for te in fl:
            tr = np.setdiff1d(np.arange(n), te)
            if nme == 'Kalgoorlie':
                kd = D['kd']; d2 = copy.copy(kd); d2.coords = coords[tr]; d2.au_log = vals[tr]; d2.au_raw = kd.au_raw[tr]
                d2.n = len(tr); d2.hole_ids = [kd.hole_ids[i] for i in tr]
                e = core.EmpiricalVariogram(d2)
            else:
                e = core.GenericEmpiricalVariogram(core.GenericFieldData(coords[tr], vals[tr]))
            e.compute_all(); e.fit_all()
            for fm in FORMULATIONS:
                try:
                    m = fit_formulation(fm, e, FIT[nme][fm].kernel, D['nr'], nme)
                    P[fm][te] = predict_set(coords[tr], vals[tr], coords[te], m.cov_func, m.cov_diagonal(), kpp)
                except Exception as ex:
                    _log('   fold failure', fm, str(ex)[:60])
            try:
                m = core.OldVSKHeuristic(e, kernel=FIT[nme][REF].kernel)
                P[REF][te] = predict_set(coords[tr], vals[tr], coords[te], m.cov_func, m.cov_diagonal(), kpp)
            except Exception as ex: _log('   fold failure reference', str(ex)[:60])
            try:
                m = fit_iso(coords[tr], vals[tr], FIT[nme][ISO].kernel)
                P[ISO][te] = predict_set(coords[tr], vals[tr], coords[te], m.cov_func, m.cov_diagonal(), kpp)
            except Exception as ex: _log('   fold failure isotropic', str(ex)[:60])
        for lab, p in P.items():
            ok = ~np.isnan(p)
            rows.append(dict(dataset=nme, model=lab, folds=k, n_pred=int(ok.sum()), R2_nested=r2(vals[ok], p[ok]), RMSE_nested=rmse(vals[ok], p[ok])))
        _log(f'  nested CV {nme}: {k} folds in {time.time()-t0:.0f} s')
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Matern kernels
def matern_check(DS, psd_table):
    """Add Matern 3/2 and 5/2 kernels (same 5%-at-practical-range convention): PSD, AICc, LOO R2."""
    orig = core._kernel_unit
    S32 = brentq(lambda s: (1 + s) * np.exp(-s) - 0.05, 0.1, 20)
    S52 = brentq(lambda s: (1 + s + s * s / 3) * np.exp(-s) - 0.05, 0.1, 20)
    def ku(r, kernel):
        r = np.atleast_1d(np.asarray(r, float))
        if kernel == 'matern32': return 1 - (1 + S32 * r) * np.exp(-S32 * r)
        if kernel == 'matern52': return 1 - (1 + S52 * r + (S52 * r) ** 2 / 3) * np.exp(-S52 * r)
        return orig(r, kernel)
    core._kernel_unit = ku; rows = []
    try:
        for nme, D in DS.items():
            for kern in ('matern32', 'matern52'):
                for fm in FORMULATIONS:
                    m = fit_formulation(fm, D['ev'], kern, D['nr'], nme)
                    Cm = core.PSDAnalysis.build_matrix(D['coords'], m.cov_func, m.cov_diagonal()); e = np.linalg.eigvalsh(Cm)
                    L = loo(D['coords'], D['vals'], m.cov_func, m.cov_diagonal(), D['k_pp'])
                    rows.append(dict(dataset=nme, kernel=kern, model=fm, aicc=float(m.aicc()), R2=r2(D['vals'], L['preds']), lmin=e.min(), psd=bool(e.min() > -1e-10)))
            _log(f'  Matern {nme} done')
    finally:
        core._kernel_unit = orig
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- restarts, quadrature, UK
def restart_robustness(DS, FIT, n_starts=40):
    """Single-start fits from n_starts random seeds: share of starts within 1% / 5% of the best cost."""
    rows = []
    for nme, D in DS.items():
        for fm in FORMULATIONS:
            costs = []
            for s in range(n_starts):
                m = CLS[fm](D['ev'], FIT[nme][fm].kernel)
                try:
                    if fm == 'CZM': m.fit(n_restarts=1, seed=1000 + s, bound=5.0)
                    else: m.fit(n_restarts=1, seed=1000 + s)
                    costs.append(float(np.sum(np.asarray(m._residuals(m.params)) ** 2)))
                except Exception: pass
            c = np.array(costs); b = c.min()
            rows.append(dict(dataset=nme, model=fm, n=len(c), best_cost=b, within1pct=np.mean(c <= 1.01 * b), within5pct=np.mean(c <= 1.05 * b),
                             median_ratio=np.median(c / b), cv=c.std() / c.mean()))
        _log(f'  restarts {nme} done')
    return pd.DataFrame(rows)


def quadrature_check(DS, FIT):
    """CZM covariance with 24 versus 96 Gauss-Legendre nodes."""
    x24, w24 = np.polynomial.legendre.leggauss(24); x96, w96 = np.polynomial.legendre.leggauss(96)
    s24 = ((np.pi / 2) * (x24 + 1), (np.pi / 2) * w24); s96 = ((np.pi / 2) * (x96 + 1), (np.pi / 2) * w96)
    keep = (core._PHI_NODES, core._PHI_WEIGHTS); rows = []
    try:
        for nme, D in DS.items():
            m = FIT[nme]['CZM']; c = D['coords']; idx = np.arange(0, len(c), max(1, len(c) // 40))[:40]
            cm = lambda: np.array([[m.cov_func(c[i], c[j]) if i != j else m.cov_diagonal() for j in idx] for i in idx])
            core._PHI_NODES, core._PHI_WEIGHTS = s24; C24 = cm(); R24 = r2(D['vals'], loo(c, D['vals'], m.cov_func, m.cov_diagonal(), D['k_pp'])['preds'])
            core._PHI_NODES, core._PHI_WEIGHTS = s96; C96 = cm(); R96 = r2(D['vals'], loo(c, D['vals'], m.cov_func, m.cov_diagonal(), D['k_pp'])['preds'])
            rows.append(dict(dataset=nme, max_abs_dC=np.abs(C24 - C96).max(), max_rel_to_sill=np.abs(C24 - C96).max() / m.cov_diagonal(), R2_24=R24, R2_96=R96))
    finally:
        core._PHI_NODES, core._PHI_WEIGHTS = keep
    return pd.DataFrame(rows)


def uk_vs_ok(DS, FIT):
    """Leave-one-out R2 with a linear drift in (x, y) against ordinary kriging, covariance parameters unchanged."""
    rows = []
    for nme, D in DS.items():
        for lab, m in FIT[nme].items():
            p_ok = loo(D['coords'], D['vals'], m.cov_func, m.cov_diagonal(), D['k_pp'])['preds']
            L = loo(D['coords'], D['vals'], m.cov_func, m.cov_diagonal(), D['k_pp'], drift=1)
            rows.append(dict(dataset=nme, model=lab, R2_OK=r2(D['vals'], p_ok), R2_UKlin=r2(D['vals'], L['preds']),
                             MSDR_UK=float(np.mean(((D['vals'] - L['preds']) ** 2) / np.clip(L['var'], 1e-9, None)))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- reference sensitivity, scale invariance, vertical
def reference_sensitivity(DS):
    """Smallest eigenvalue of the reference covariance matrix after changing one ingredient at a time."""
    out = []
    for nme, D in DS.items():
        ev, coords = D['ev'], D['coords']
        for kern in KERNELS:
            base = core.OldVSKHeuristic(ev, kernel=kern)
            lm = lambda m: np.linalg.eigvalsh(core.PSDAnalysis.build_matrix(coords, m.cov_func, m.cov_diagonal())).min()
            res = {'as fitted': lm(base)}
            m = copy.copy(base); m.b_str = np.mean([ev.fitted[d]['C'] for d in ev.DIRECTIONS][:3]); res['sill w/o 135deg'] = lm(m)
            for f in (0.5, 2.0):
                m = copy.copy(base); m.b_str = base.b_str * f; res[f'sill x{f}'] = lm(m)
            m = copy.copy(base); m.a_max = m.a_min + 0.5 * (base.a_max - base.a_min); res['range contrast x0.5'] = lm(m)
            m = copy.copy(base); m.a_max = m.a_min; res['isotropic (a_max=a_min)'] = lm(m)
            m = copy.copy(base); m.a_min = max(m.a_max - 1.5 * (base.a_max - base.a_min), 1.0); res['range contrast x1.5'] = lm(m)
            out += [dict(dataset=nme, kernel=kern, variant=k, lmin=v) for k, v in res.items()]
    return pd.DataFrame(out)


def scale_invariance(DS, FIT):
    """Multiply a fitted covariance by c = 5: LOO predictions, R2, condition number unchanged; lambda_min scales by c."""
    D = DS['Kalgoorlie']; coords, vals = D['coords'], D['vals']; n = len(vals); rows = []
    mods = {FIT['Kalgoorlie']['3D-VSK-Elliptical'].kernel: FIT['Kalgoorlie']['3D-VSK-Elliptical']}
    other = 'spherical' if 'spherical' not in mods else 'gaussian'
    mods[other] = fit_formulation('3D-VSK-Elliptical', D['ev'], other, D['nr'], 'Kalgoorlie')
    for kern, m in mods.items():
        out = {}
        for c in (1.0, 5.0):
            diag = c * m.cov_diagonal(); cf = lambda xi, xj, c=c, m=m: c * m.cov_func(xi, xj)
            K = np.empty((n, n))
            for a in range(n):
                K[a, a] = diag
                for b in range(a + 1, n): K[a, b] = K[b, a] = cf(coords[a], coords[b])
            e = np.linalg.eigvalsh(K); L = loo(coords, vals, cf, diag, None)
            out[c] = dict(lmin=e.min(), kappa=e.max() / e.min(), preds=L['preds'], var=L['var'])
        p1, p5 = out[1.0], out[5.0]
        rows.append(dict(kernel=kern, lmin1=p1['lmin'], lmin5=p5['lmin'], ratio_lmin=p5['lmin'] / p1['lmin'], kappa1=p1['kappa'], kappa5=p5['kappa'],
                         max_abs_pred_diff=np.max(np.abs(p1['preds'] - p5['preds'])), var_ratio_min=np.min(p5['var'] / p1['var']),
                         var_ratio_max=np.max(p5['var'] / p1['var']), R2_1=r2(vals, p1['preds']), R2_5=r2(vals, p5['preds'])))
    return pd.DataFrame(rows)


def vertical_sensitivity(DS, FIT, fvs=(None, 0.1, 0.2, 0.4, 0.6, 1.0, 2.0, 10.0)):
    """Post hoc vertical distance term for the elliptical model (needs a z column; lignite only)."""
    if 'Thickness' not in DS: return pd.DataFrame()
    D = DS['Thickness']; coords, vals = D['coords'], D['vals']; n = len(vals); rows = []
    models = {FIT['Thickness']['3D-VSK-Elliptical'].kernel: FIT['Thickness']['3D-VSK-Elliptical']}
    other = 'spherical' if 'spherical' not in models else 'gaussian'
    models[other] = fit_formulation('3D-VSK-Elliptical', D['ev'], other, D['nr'], 'Thickness')
    def make(m, fv):
        C0, C, amax, amin, th = m.params
        def cf(xi, xj):
            if np.allclose(xi, xj): return float(C0 + C)
            dx, dy, dz = xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]
            r = float(m._r_eff(dx, dy, amax, amin, th)); hh = np.hypot(dx, dy)
            adir = hh / r if (hh > 0 and r > 0) else max(amax, amin)
            r3 = np.sqrt(r ** 2 + (dz / (fv * adir)) ** 2) if fv is not None else r
            return float(C - C * np.asarray(core._kernel_unit(r3, m.kernel)).item())
        return cf
    for kern, m in models.items():
        for fv in fvs:
            cf = make(m, fv); diag = m.cov_diagonal(); L = loo(coords, vals, cf, diag, D['k_pp'])
            K = np.empty((n, n))
            for a in range(n):
                K[a, a] = diag
                for b in range(a + 1, n): K[a, b] = K[b, a] = cf(coords[a], coords[b])
            e = np.linalg.eigvalsh(K)
            rows.append(dict(kernel=kern, fv=('2D' if fv is None else fv), R2=r2(vals, L['preds']), RMSE=rmse(vals, L['preds']), lmin=e.min(), psd=bool(e.min() > -1e-10)))
    return pd.DataFrame(rows)


def pykrige_crosscheck(DS, seed=0):
    """Compare our ordinary kriging (isotropic model, all points) with PyKrige at 40 random points."""
    try:
        from pykrige.ok import OrdinaryKriging
    except ImportError:
        _log('  PyKrige not installed: skipping (pip install pykrige)'); return pd.DataFrame()
    rows = []
    def check(label, coords, vals, kernel):
        iso = fit_iso(coords, vals, kernel); rs = np.random.default_rng(seed); lo, hi = coords.min(0), coords.max(0)
        pts = np.column_stack([rs.uniform(lo[0], hi[0], 40), rs.uniform(lo[1], hi[1], 40)]); P = np.column_stack([pts, np.zeros(40)])
        m = len(vals); K = np.empty((m, m))
        for a in range(m):
            K[a, a] = iso.cov_diagonal()
            for b in range(a + 1, m): K[a, b] = K[b, a] = iso.cov_func(coords[a], coords[b])
        ours = np.zeros(40)
        for i, x0 in enumerate(P):
            k0 = np.array([iso.cov_func(coords[a], x0) for a in range(m)])
            A = np.zeros((m + 1, m + 1)); A[:m, :m] = K; A[:m, m] = 1; A[m, :m] = 1
            ours[i] = np.linalg.solve(A, np.concatenate([k0, [1]]))[:m] @ vals
        if kernel in ('spherical', 'exponential'):
            ok = OrdinaryKriging(coords[:, 0], coords[:, 1], vals, variogram_model=kernel, variogram_parameters=[iso.C + iso.C0, iso.a, iso.C0], verbose=False, enable_plotting=False)
        else:
            gam = lambda params, h: params[2] + params[0] * (1 - np.exp(-3 * (h / params[1]) ** 2))
            ok = OrdinaryKriging(coords[:, 0], coords[:, 1], vals, variogram_model='custom', variogram_function=gam, variogram_parameters=[iso.C, iso.a, iso.C0], verbose=False, enable_plotting=False)
        pk, _ = ok.execute('points', pts[:, 0], pts[:, 1]); d = float(np.max(np.abs(ours - np.asarray(pk))))
        rows.append(dict(case=label, kernel=kernel, nugget=iso.C0, max_abs_diff=d, rel_to_sd=d / float(np.std(vals))))
    for kern in KERNELS: check('Kalgoorlie (n=20)', DS['Kalgoorlie']['coords'], DS['Kalgoorlie']['vals'], kern)
    if 'Calorific' in DS:
        sub = np.random.default_rng(1).choice(len(DS['Calorific']['vals']), 60, replace=False)
        for kern in KERNELS: check('Lignite calorific subset (n=60)', DS['Calorific']['coords'][sub], DS['Calorific']['vals'][sub], kern)
    return pd.DataFrame(rows)
