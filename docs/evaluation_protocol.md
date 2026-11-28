# Evaluation Protocol

_Milestone M4._

| Protocol | Priority | Matches the paper? |
|---|---|---|
| Leave-one-location-out (LOLO), 5 folds | Primary | No: the paper only trains on one site and tests on another |
| Genotype GroupKFold (5 folds) within each location | Secondary | Yes: the paper's main scheme, used to compare with its numbers |
| Random plot split | Diagnostic only | The paper found no significant difference vs genotype folds within a site |

**Metrics:** MAE, RMSE, R² (coefficient of determination, can be negative), all in source
`yieldPerAcre` units (bu/acre); plus **squared Pearson r** for comparison with the paper.
Report per location and pooled. All modality comparisons use the same common test plots.

> The paper's "R²" is the squared Pearson correlation between observed and predicted yield.
> It is never negative and ignores bias, so it is not the same as scikit-learn's `r2_score`.
> Always label which one a number is.

## Leakage checks
- All time points / crops / augmentations of a plot stay in one split.
- In genotype folds, all plots of a hybrid stay in one fold.
- No test-location data used for scalers, imputation, feature selection, calibration or tuning.
- No features acquired after the prediction cut-off.
- No yield-derived, harvest-derived or post-harvest inputs.
- Test metrics never used for model selection.
- Management fields that are constant within a site (irrigation, plot length) are excluded from LOLO
  models unless explicitly tested as an ablation; they encode site identity.

## Baseline from the paper
Shrestha et al. (2025), https://doi.org/10.1002/ppp3.10613. Random Forest, features from the first
three time points merged, 5-fold genotype GroupKFold **within each location** (new hybrids, seen site).
Values are squared Pearson r:

| Location | Satellite | UAV |
|---|---|---|
| Lincoln | 0.51 | 0.45 |
| MOValley | 0.48 | 0.45 |
| Ames | 0.36 | 0.46 |
| Crawfordsville | 0.17 | 0.16 |
| Scottsbluff | 0.16 | 0.15 |

Cross-location transfer in the paper (satellite, train on one location and time point, test on
another location): median 0.04, maximum about 0.33–0.39 (the paper gives both figures).
UAV-only maximum out-of-location: 0.31. Best time points were late July to early August.

Their features: mean, median and sum of each band, plus vegetation indices (satellite: GLI, NGRDI, NDVI,
GNDVI, SAVI, NDRE; UAV: GLI, NGRDI). That gives 36 satellite and 15 UAV features. Padding and outlier
pixels were removed first.

**What we add:** a joint UAV + satellite model, and training on four pooled sites with a fifth held out.
Expect low LOLO scores; any clear gain over the paper's one-site-to-one-site transfer is a result.

## Frozen split
_Record test location IDs and split file paths here._
