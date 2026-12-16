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

## Models and tuning (M5)
- Every model is a scikit-learn pipeline (median imputation → standardisation for Ridge → model)
  fitted on the training rows of a fold only (`src/agrifusion/models/registry.py`).
- Grids live in `configs/evaluation.yaml`. Inside each outer LOLO fold, settings are chosen by
  leave-one-location-out over the training sites, scored by RMSE averaged over the inner
  held-out sites, then refitted on all training rows (`src/agrifusion/evaluation/cv.py`).
- `scripts/train_baselines.py` saves one prediction per test plot and run
  (`outputs/predictions/predictions.parquet`); `scripts/evaluate.py` computes every metric from
  that file only, after checking that all runs compared within a site set and cut-off use
  identical test plots.
- Metric rows per run: each location, `SITE_MEAN` (unweighted mean of the per-location metrics)
  and `ALL` (pooled). Pooled correlations mix site levels and can mislead: under LOLO the naive
  mean has pooled Pearson r = −0.84, whose square (0.71) looks good. Always read the sign.
- **Selection, ablations, demo model** (`scripts/train_baselines.py`): the model with the lowest
  mean inner RMSE on fused features, primary cut-off, all sites is "selected" (test scores are
  never read; `select_by_inner_score`). Ablations rerun it with extra columns (`variant` =
  `summary` or `nitrogen`). It is then refitted, checked to reproduce its saved predictions
  exactly, and its fitted model per outer fold is saved with `model_info.json`. The demo predicts
  a plot only with the fold model whose `test_location` is that plot's site.
- Leakage tests (`tests/test_cv.py`): replacing a held-out site's yields with an absurd value
  leaves its predictions unchanged; changing its features leaves its fold's fitted model
  unchanged; the naive mean equals the mean of the training sites only.

## Reference baselines and uncertainty (M5)
- **Hybrid baseline** (`scripts/run_hybrid_baseline.py`): a hybrid's yield relative to the site mean,
  averaged over the training sites. `hybrid_mean` uses nothing else; `ridge_hybrid` adds it to the
  image features. For training rows it is computed without the row's own site, also inside tuning,
  because otherwise the feature would contain the row's own yield.
- **Paper replication** (`scripts/replicate_paper.py`): the paper's features (mean, median, sum; TP1–3
  side by side), Random Forest with 500 trees, the frozen genotype folds within each site.
- **Intervals** (`scripts/error_analysis.py`): 2,000 bootstrap draws of whole hybrids, the same draw
  for every run, so differences are paired. Models are not refitted and sites are not resampled:
  the intervals describe these five sites, not new ones.

## Frozen split
Frozen on 2026-12-12 by `uv run python scripts/build_splits.py` (code:
`src/agrifusion/evaluation/splits.py`; settings: `configs/evaluation.yaml`, seed 42, 5 folds).
It covers the 2,131 `model_ready` plots of `plots.parquet`. Each file has one row per plot:
`plot_id, location, genotype, fold`, where `fold` is the fold in which the plot is a **test** plot.

| File | Scheme | Folds |
|---|---|---|
| `data/splits/lolo.csv` | Leave-one-location-out (primary) | 0 Ames 487, 1 Crawfordsville 488, 2 Lincoln 504, 3 MOValley 163, 4 Scottsbluff 489 test plots |
| `data/splits/genotype_kfold.csv` | Genotype folds within each location (paper comparison) | 5 per location; no hybrid in two folds of a site; fold sizes differ by at most 3 plots (MOValley 32–33, Lincoln 99–102) |
| `data/splits/random_kfold.csv` | Random folds within each location (diagnostic only) | 5 per location |
| `data/splits/split_manifest.json` | Seed, counts per location × fold, hashes | |

`data/` is not in Git, so the split is fixed by its hashes. Rebuilding gives byte-identical files,
and the script stops rather than overwrite a different existing split (`--force` overrides).
`tests/test_splits.py` checks the files against these hashes and the leakage rules.

| File | SHA-256 |
|---|---|
| `lolo.csv` | `5cc53763c7aee988170e2226a8137b45977ba713dd71398c26e881d2053e882a` |
| `genotype_kfold.csv` | `2648c17851f116f8375d17fa88d39a188415e7e11dd1019b77a8bf13ea6cccc7` |
| `random_kfold.csv` | `f45f7926ace2ed14ca61521efde685a07c7539edccce2c7b385a69ea31a49a6b` |

**How the folds are used**
- LOLO fold *k*: test = the held-out location; train = the other four. Any tuning inside the fold
  uses leave-one-location-out over those four training sites; the test site is never touched.
- Genotype and random folds are defined *within* a location: test = one fold of that site, train =
  its other four folds. Other sites are not used.
- Genotype folds were assigned by shuffling each site's hybrids (seed 42) and placing them, largest
  first, into the fold with the fewest plots, so the repeated check hybrid (up to 29 plots in one
  site) does not unbalance a fold.
- **Sensitivity analysis `no_scottsbluff`:** the same LOLO folds with Scottsbluff removed from
  training and testing for every modality (4 folds), because its UAV images have a colour cast.
  Headline results use all five sites; both tables are reported.
- Prediction cut-offs (calendar dates: primary 12 Aug 2022, early 28 Jul 2022) do not change the
  folds: a plot keeps its fold at every cut-off.
- Features come only from the groups in `data/processed/datasets/ml_dataset_features.json`.
  The primary comparison uses `uav_latest`, `sat_latest` and both together on the same plots;
  the `*_summary` groups are an ablation. `tests/test_no_future_features.py` checks that no row
  uses an image after its cut-off and that no yield-, flowering- or site-identifying column is a
  feature.
