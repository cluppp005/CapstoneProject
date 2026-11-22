# Evaluation Protocol

_Milestone M4._

| Protocol | Priority |
|---|---|
| Leave-one-location-out (LOLO) | Primary |
| Genotype GroupKFold | Secondary |
| Random plot split | Diagnostic only |

**Metrics:** MAE, RMSE, R2 (source `yieldPerAcre` units), Pearson r (supplementary), per-location metrics.
All modality comparisons use the same common test plots.

## Leakage checks
- All time points / crops / augmentations of a plot stay in one split.
- No test-location data used for scalers, imputation, feature selection, calibration or tuning.
- No features acquired after the prediction cut-off.
- No yield-derived, harvest-derived or post-harvest inputs.
- Test metrics never used for model selection.

## Frozen split
_Record test location IDs and split file paths here._
