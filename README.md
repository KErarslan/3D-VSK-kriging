# 3D-VSK: structurally PSD covariance formulations for anisotropic kriging

Code accompanying the manuscript *3D Variogram Surface Kriging (3D-VSK): A
Comparison of Four Structurally PSD Covariance Formulations on Gold and Lignite
Data* (submitted).

## What this is

Directional variogram models are often combined by selecting or interpolating
between discrete directions, which does not guarantee a positive semi-definite
(PSD) kriging covariance matrix. This repository implements four covariance
formulations whose PSD property follows from their construction, and a
heuristic reference whose PSD status can only be checked numerically:

1. **3D-VSK-Elliptical**: a corrected geometric-anisotropy model.
2. **CZM (Continuous Zonal Mixture)**: a continuous directional mixture,
   one parametrization of the framework of Allard et al. (2016).
3. **KernelSum**: a finite kernel sum, the other parametrization of that framework.
4. **Nested-LMR**: a reparametrized classical nested model.
5. **3D-VSK-empirical** (reference): the original heuristic ellipsoidal formula.

The manuscript reports that all four structurally PSD formulations were PSD in
every fit, that none showed a demonstrated accuracy gain over isotropic ordinary
kriging except at the small Kalgoorlie site under nested cross-validation, and
that the ranking among them is not stable. The benefit is validity and
reliability, not accuracy. See the manuscript for the details and limits.

## Contents

```
.
├── 3DSurfaceKriging.ipynb              main pipeline (run this)
├── vsk/                                core classes (extracted from the notebook), baselines
├── validation/
│   ├── run_validation.py               command-line runner (--quick for a short run)
│   ├── 3D-VSK_validation.ipynb         Colab wrapper around the runner
│   ├── vsk_validation.py, simulation.py
│   └── README.md                       output files and the manuscript tables they match
├── data/
│   ├── synthetic_lignite_generator.py  generator of the synthetic stand-in data
│   ├── synthetic_lignite.csv           pre-generated synthetic data (191 rows)
│   └── README.md
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

The notebook contains: the formulations and the reference, empirical variograms,
PSD (eigenvalue) analysis, the leave-one-out benchmark with AICc kernel
selection and multi-start fitting, block-model resource estimation with
cut-off, and the synthetic PSD counterexample.

The validation checks that the manuscript reports beyond this notebook (isotropic ordinary-kriging
baseline, nested cross-validation, controlled simulation, Matérn kernels, universal-kriging drift check,
PyKrige cross-check, restart robustness, quadrature accuracy, scale invariance, vertical-anisotropy
sensitivity) are in `validation/`; see `validation/README.md`. The real lignite data cannot be shared,
so those scripts run on a synthetic stand-in, and results on it do not reproduce the lignite numbers of the
manuscript. The Kalgoorlie and simulation results do.

## Quick start

In Google Colab, open `3DSurfaceKriging.ipynb` and choose Runtime → Run all.
Locally:

```
git clone https://github.com/KErarslan/3D-VSK-kriging.git
cd 3D-VSK-kriging
pip install -r requirements.txt
jupyter notebook 3DSurfaceKriging.ipynb
```

Figures, tables and fitted parameters are written to `figures/`, `results/`
and `params/`.

## Data availability

**Kalgoorlie (gold).** Included in the notebook. Derived from the publicly
available report of Riversgold Limited (2022), limited to 20 drill holes, with
coordinates and grades partly adjusted as described in the manuscript. It is a
modified dataset and is not endorsed by Riversgold Limited.

**Lignite.** The real drill hole data of the Western Anatolian lignite deposit
belong to the mine owner, who requested that the site remain unnamed, and
cannot be redistributed; requests can be addressed to the author, who can
share them only to the extent the owner permits. To show that the pipeline runs
end to end, `data/synthetic_lignite_generator.py` produces a synthetic dataset
calibrated to summary statistics of the real data. Results on the synthetic
data illustrate the code only and do not reproduce the numerical results of the
manuscript.

## Requirements

See `requirements.txt`. Tested with Python 3.10 or later.

## Citation

Please cite the manuscript once published (see `CITATION.cff`) and the work it
builds on:

> Allard, D., Senoussi, R., Porcu, E., 2016. Anisotropy models for spatial
> data. *Mathematical Geosciences* 48, 305–328.
> https://doi.org/10.1007/s11004-015-9594-x

> Erarslan, K., 2001. Three dimensional variogram modeling and kriging. In:
> Xie, H., Wang, Y., Jiang, Y. (Eds.), Proceedings of the 29th International
> Symposium on Application of Computers and Operations Research in the
> Mineral Industries (APCOM 2001), Beijing. A.A. Balkema, Rotterdam, pp. 51-56.

## License

MIT, see `LICENSE`.

## AI assistance

Parts of the code were developed with the assistance of Claude (Anthropic) as a
coding and refactoring tool. The scientific content, methodology and validation
of results are the responsibility of the author.
