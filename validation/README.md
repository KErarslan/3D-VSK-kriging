# Validation checks

Code behind the results of the manuscript that are not produced by the main notebook
(`3DSurfaceKriging.ipynb`): the isotropic ordinary-kriging baseline, nested cross-validation,
the controlled simulation and the robustness checks of Online Resource 1.

```
pip install -r requirements.txt pykrige          # pykrige is only used for the cross-check
python validation/run_validation.py --quick      # about 15-25 min on two cores
python validation/run_validation.py              # full design, roughly 1-2 hours
```

or open `validation/3D-VSK_validation.ipynb` in Colab (set `QUICK = False` for the full design).
Tables are written as CSV to `validation_outputs/`. Options: `--no-lignite`, `--lignite my_table.csv`,
`--only fit,loo,nested,matern,robust,checks,sim`, `--jobs N`.

## Data and what reproduces

* **Kalgoorlie** (n = 20, ln Au): embedded in the repository; all Kalgoorlie results reproduce.
* **Simulation**: needs no data; reproduces (fixed seeds).
* **Lignite**: the real data belong to the mine owner, who asked that the site remain unnamed, and cannot be
  shared. The scripts run on the synthetic stand-in `data/synthetic_lignite.csv`
  (or on your own table with columns `x, y, thickness_m, calorific_kcal_kg, coal_top_masl`).
  **Results on the synthetic table do not reproduce the lignite numbers of the manuscript.**
  The code is the same that produced them.

## Output files and the manuscript items they correspond to

| File | Content | Manuscript / Online Resource 1 |
|---|---|---|
| `psd_table.csv` | smallest eigenvalue, PSD status, AICc for every formulation, kernel and data set | Tables 1, S2.1-S2.3 |
| `bench_loo.csv` | non-nested leave-one-out R2, RMSE, bootstrap CI (paired with isotropic OK), MSDR, 95% coverage | Tables 2, 5; Figs 5, 7 |
| `nested_cv.csv` | nested cross-validation: every variogram parameter refitted inside each fold | Tables 2, 5 |
| `matern_results.csv` | Matérn 3/2 and 5/2 kernels: PSD, AICc, R2 | Table S2.4 |
| `uk_vs_ok.csv` | linear-drift (universal kriging) check, covariance parameters unchanged | Table S6.2 |
| `ref_sensitivity.csv` | smallest eigenvalue of the reference model after one-at-a-time input changes | Table S6.4 |
| `pykrige_crosscheck.csv` | solver cross-check against PyKrige (isotropic model) | Table S6.5 |
| `restart_robustness.csv` | single-start fits from random seeds, share within 1% / 5% of the best cost | Table S6.6 |
| `quadrature_check.csv` | CZM covariance with 24 versus 96 Gauss-Legendre nodes | Table S6.7 |
| `scale_invariance.csv` | covariance multiplied by 5: predictions, R2, condition number | Table S4.2 |
| `vertical_sensitivity.csv` | post hoc vertical distance term (lignite only) | Table S4.1 |
| `sim_all.csv`, `sim_gap_to_oracle.csv`, `sim_catastrophic_pct.csv`, `sim_vs_iso.csv` | controlled simulation (224 fields in the full design). `sim_vs_iso.csv`: `pct_rmse_vs_iso` (with CI) is the Table 7 body and the oracle row; `median_pct` is the Table 7 reference row; `sim_catastrophic_pct.csv` is its last row | Section 5.3, Table 7 |

Not repeated here: the block-model resource figures and cut-off tables (Tables 3, 6, S5.x; main notebook,
section 6) and the synthetic PSD counterexample (Fig. S1; main notebook, section 9).

## Conventions

* Kernel of the four jointly fitted formulations: lowest AICc among spherical, exponential, Gaussian.
  Kernel of the reference and of isotropic OK: highest leave-one-out R2.
* Kalgoorlie: full leave-one-out (nested: 20 folds). Lignite: 20-nearest-neighbour kriging; nested 10-fold.
* A fit counts as PSD when the smallest eigenvalue of the data covariance matrix exceeds -1e-10.
* Simulation: catastrophic = R2 < -1 on the 150 test points.
* Fits use fixed seeds; the full run is deterministic up to library versions.

Wall-clock times are for single-threaded Python on a cloud machine and are indicative only.
