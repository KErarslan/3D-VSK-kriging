"""Run the validation checks and write CSV tables to validation_outputs/.

  python validation/run_validation.py --quick          # minutes: Kalgoorlie + synthetic lignite, short simulation
  python validation/run_validation.py                  # full design (about an hour)
  python validation/run_validation.py --lignite my_table.csv   # your own lignite-type table
"""
import argparse, os, sys, time
import matplotlib; matplotlib.use('Agg')
sys.path.insert(0, os.path.dirname(__file__))
import vsk_validation as V
import simulation as SIM


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='fewer restarts/repetitions; Kalgoorlie plus synthetic lignite')
    ap.add_argument('--out', default='validation_outputs'); ap.add_argument('--lignite', default=None)
    ap.add_argument('--no-lignite', action='store_true'); ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--only', default='', help='comma list: fit,loo,nested,matern,robust,sim,checks')
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True); T0 = time.time()
    only = set(filter(None, a.only.split(','))) or {'fit', 'loo', 'nested', 'matern', 'robust', 'sim', 'checks'}
    w = lambda df, name: (df.to_csv(os.path.join(a.out, name), index=False), print(f'  wrote {name} ({len(df)} rows)', flush=True))
    print('Loading data'); DS = V.load_datasets(a.lignite, with_lignite=not a.no_lignite)
    print('Fitting all formulations (3 kernels)'); FIT, PSD = V.fit_everything(DS); w(PSD, 'psd_table.csv')
    print(PSD[PSD.model.isin(V.FORMULATIONS)].groupby('dataset').psd.all().to_string())
    if 'loo' in only: print('Non-nested leave-one-out'); w(V.benchmark_loo(DS, FIT, B=500 if a.quick else 4000), 'bench_loo.csv')
    if 'nested' in only:
        print('Nested cross-validation'); folds = {'Kalgoorlie': 20}
        w(V.nested_cv(DS, FIT, folds=folds), 'nested_cv.csv')
    if 'matern' in only: print('Matern kernels'); w(V.matern_check(DS, PSD), 'matern_results.csv')
    if 'robust' in only:
        print('Restart robustness'); w(V.restart_robustness(DS, FIT, n_starts=10 if a.quick else 40), 'restart_robustness.csv')
        print('Quadrature'); w(V.quadrature_check(DS, FIT), 'quadrature_check.csv')
    if 'checks' in only:
        print('UK vs OK'); w(V.uk_vs_ok(DS, FIT), 'uk_vs_ok.csv')
        print('Reference sensitivity'); w(V.reference_sensitivity(DS), 'ref_sensitivity.csv')
        print('Scale invariance'); w(V.scale_invariance(DS, FIT), 'scale_invariance.csv')
        vs = V.vertical_sensitivity(DS, FIT)
        if len(vs): w(vs, 'vertical_sensitivity.csv')
        pk = V.pykrige_crosscheck(DS)
        if len(pk): w(pk, 'pykrige_crosscheck.csv')
    if 'sim' in only:
        print('Controlled simulation'); S = SIM.run(reps=2 if a.quick else 14, n_jobs=a.jobs, out_csv=os.path.join(a.out, 'sim_all.csv'))
        gap, cat, gain = SIM.summarize(S); w(gap.reset_index(), 'sim_gap_to_oracle.csv'); w(cat.reset_index(), 'sim_catastrophic_pct.csv'); w(gain, 'sim_vs_iso.csv')
    print(f'Done in {(time.time()-T0)/60:.1f} min -> {a.out}/')


if __name__ == '__main__':
    main()
