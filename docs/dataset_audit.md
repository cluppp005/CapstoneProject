# Dataset Audit

_Milestones M1–M2._ The figures below are copied from the output of `scripts/inspect_archive.py`,
`scripts/audit_ground_truth.py` and `scripts/build_image_manifest.py` (written to `outputs/metrics/`). Re-run the scripts to regenerate them;
if they disagree with this page, the script output wins.

## Archive
- File: `DataPublication_final.zip`
- Source: https://doi.org/10.5061/dryad.905qftttm
- Download date: 2026-11-23 16:00
- Size: 3,197,721,865 bytes (about 3.20 GB, as listed on Dryad)
- SHA-256: `d7028713ac59c9cf20347c5b9afcb9306d15a6a37283dd2a0d24c6806b008683` (verified by script)
- Contents: 21,886 files, 3.45 GB uncompressed; 7,281 UAV plot PNGs, 14,562 Pléiades plot TIFs,
  36 Airbus field-level PNGs, ground truth, dates workbook, documentation notebook.
- All plot-image filenames match `Location-TP<n>-<experiment>_<range>_<row>.<ext>` and agree with
  their folder (0 parse issues).

## Ground truth (`GroundTruth/HYBRID_HIPS_V3.5_ALLPLOTS.csv`)
- **Rows:** 2,291 across 5 locations (no North Platte rows).
- **Plot key:** `location + experiment + range + row` is unique (0 duplicates).
  `location + range + row` alone is **not** unique (244 rows collide across experiments).
  The `index` column is not unique and must not be used as an ID.
- **Hybrids:** 84 unique genotypes; all 84 appear at every location.
- **Target:** `yieldPerAcre`, bushels/acre at 15.5% moisture. 2,131 present, 160 missing.
  Range 1.67–243.93; none zero/negative or above 350.
- **Rows without genotype:** 134 (no genotype, planting date, plot length or yield). These look like
  filler/border plots: Ames 49, Lincoln 28, Crawfordsville 33, MOValley 8, Scottsbluff 16.
- **Missing yield with a genotype:** 26 (Scottsbluff 20, MOValley 5, Crawfordsville 1).
- **Phenology:** `daysToAnthesis` / `GDDToAnthesis` missing for about 56% of rows; flowering-time
  data are post-planting and must not be used for early prediction.

| Location | Rows | With yield | Mean yield (bu/acre) | Planting date(s) | Experiments |
|---|---|---|---|---|---|
| Ames | 536 | 487 | 130.3 | 2022-05-22, 2022-05-23 | 4231, 4232, 4233 |
| Crawfordsville | 522 | 488 | 165.1 | 2022-05-11 | 4351, 4352, 4353 |
| Lincoln | 532 | 504 | **41.2** | 2022-05-22 | hybrids |
| MOValley | 176 | 163 | 152.5 | 2022-04-29 | hybrids |
| Scottsbluff | 525 | 489 | 143.4 | 2022-05-19 | n75, n150, n225 |

## Location x modality x time-point coverage
- UAV: 3 time points; Pléiades: 6 time points; same 5 locations for both.
- Each location has the same image count at every time point and in both modalities
  (Ames 672, Lincoln 532, Scottsbluff 525, Crawfordsville 522, MOValley 176).
- **Every one of the 2,131 yield-labelled plots has all 3 UAV and all 6 Pléiades time points.**
  The full-coverage paired subset is therefore the complete labelled set (gate G2 passes).
- 152 plot images per modality have no ground-truth row: 136 at Ames (672 images vs 536 rows) and
  16 at Scottsbluff (rows exist but `experiment` is blank, so the key cannot match; those rows have
  no genotype or yield anyway). No label row is missing its images.

## Acquisition dates (`DateofCollection.xlsx`)
- `Sheet1` is the tidy table (location, date, modality, TP) used by the pipeline.
  `Sheet2` is the authors' scratch analysis of UAV/satellite offsets and is ignored.
- The workbook says `Missouri Valley`; folders and ground truth say `MOValley` (alias in config).
- Days after planting, using the latest planting date per location (`acquisition_dates.csv`):

| Location | UAV TP1–3 | Pléiades TP1–6 |
|---|---|---|
| Ames | 51, 65, 80 | 54, 62, 80, 101, 112, 125 |
| Crawfordsville | 62, 76, 92 | 60, 70, 83, 125, 143, 151 |
| Lincoln | 52, 67, 74 | 57, 76, 104, 112, 120, 128 |
| MOValley | 75, 89, 103 | 75, 83, 101, 127, 135, 143 |
| Scottsbluff | 50, 64, 85 | 46, 59, 80, 91, 113, 128 |

- TP labels are not aligned across locations (UAV TP1 ranges from 50 to 75 DAP).
- Same-numbered UAV and satellite TPs differ by up to **30 days** (Lincoln TP3); TP numbers must not
  be used to pair modalities.
- Satellite TP4–TP6 have no UAV counterpart; they are late-season and need care in early-prediction cut-offs.

## Plot-to-image manifest (M2)
Produced by `scripts/build_image_manifest.py`: `data/interim/manifests/image_manifest.parquet`
(one row per plot image), `plots.parquet` (one row per keyed label row with coverage flags),
`outputs/metrics/missing_image_report.csv` and `image_manifest_summary.json`.

- **21,843 plot images** (7,281 UAV, 14,562 Pléiades) on **2,427 plot IDs**; 2,275 label rows have a
  complete key. Every image resolves to an acquisition date from `Sheet1`; DAP uses each plot's own
  planting date (Ames 4233 was planted a day later than 4231/4232).
- **2,131 model-ready plots** (yield + all 3 UAV + all 6 Pléiades time points): Ames 487,
  Crawfordsville 488, Lincoln 504, MOValley 163, Scottsbluff 489. Same as M1.
- **No label row is missing an image.** DAP range: UAV 50–103, Pléiades 46–151.
- **Pléiades headers:** all 6-band `uint16`, nodata 0, 0.3 m pixels, 11–22 × 11–27 px. CRS is
  UTM 13N/14N/15N depending on site. Band order from the embedded descriptions is
  **Red, Green, Blue, NIR, RedEdge, DeepBlue** in every file (two description variants differ only
  in rounded wavelengths). The config previously guessed NIR first; corrected.
- **UAV headers:** `uint8`, 251–728 × 318–882 px, no georeference. 5,685 files are RGBA and
  1,596 are RGB. In spot checks the alpha channel was 0 exactly where RGB was zero padding;
  M3 must handle both modes.

### Visual QC (`scripts/preview_plot_pairs.py`)
25 model-ready plots (5 per location, spread from low to high yield) were rendered with UAV RGB,
Pléiades true colour and Pléiades false colour in date order. Figures and CSVs are in
`outputs/figures/image_qc_report/` (local only: Airbus-derived).

- **UAV and Pléiades crops of a plot match:** same orientation and footprint (tall at Ames, wide
  at Lincoln), consistent with the shared plot grid described in the paper.
- **Band order confirmed spectrally.** Median NIR/Red over valid pixels is 8–13 in July–early August
  at every site and falls to 1.6–2.9 at senescence; Scottsbluff starts low (2.1 at 46 DAP) and rises
  as the canopy closes. Green > Red over green canopy.
- **Valid pixels (sample):** Pléiades 76–89% (padding is a border frame around the plot), UAV 89–98%.
  In RGBA UAV files, alpha = 0 and all-zero RGB disagree on at most 0.13% of pixels.
- Low-yield Lincoln plots show bare soil and sparse canopy by UAV TP3, as expected.

### Images without a label row (152 plots × 9 images = 1,368)
- **Ames, 136 plots: border plots.** 124 are experiment 4233 and form a complete frame around its
  labelled block (ranges 1–2 and 25, plus rows 1–2 and 11–12 of ranges 3–24; labelled plots are
  ranges 3–24, rows 3–10). The other 12 are range 1 of 4231 (rows 2–7) and 4232 (rows 17–22).
- **Scottsbluff, 16 plots: label rows with swapped range/row.** The 16 ground-truth rows with a
  blank experiment have `range` and `row` swapped compared with the filenames (row `(7, 23)` ↔
  image `n75_23_7`). They have no genotype or yield, so modelling is unaffected; no fix applied.

## Pléiades features (M3)
Produced by `scripts/extract_pleiades_features.py`: `data/processed/features/pleiades_features.parquet`,
`outputs/metrics/pleiades_features_summary.json`, `pleiades_feature_medians.csv`.

- 14,562 rows (one per plot × acquisition), 60 main features + 12 `paper_sum_` features (sums of the
  6 bands and 6 indices, as in the paper).
- Valid-pixel fraction 0.75–1.00 (median 0.83); **no image below the 0.5 threshold**, and every
  feature is finite in every image.
- **Reflectance scale confirmed:** only 0.005% of valid values exceed 1 after dividing by 10,000;
  99th-percentile band reflectance is Red 0.23, Green 0.16, Blue 0.12, NIR 0.54, RedEdge 0.29,
  DeepBlue 0.09. SAVI is kept.
- **Seasonal pattern (median NDVI of model-ready plots):** peak 0.78–0.86 in July–early August at
  every site, then senescence. Lincoln browns earliest (0.63 at 76 DAP, 0.41 at 104 DAP), matching
  the drought reported in the paper. Scottsbluff (the only irrigated site) starts sparse
  (0.37 at 46 DAP) and stays green longest (0.70 at 128 DAP). Crawfordsville reaches 0.22 by 151 DAP.

## UAV features (M3)
Produced by `scripts/extract_uav_features.py`: `data/processed/features/uav_features.parquet`,
`outputs/metrics/uav_features_summary.json`, `uav_feature_medians.csv`.

- 7,281 rows, 37 main features (5 stats × R, G, B, GLI, NGRDI, ExG, VARI; `green_cover`;
  `exg_gradient`) + 5 `paper_sum_` features (R, G, B, GLI, NGRDI).
- Valid-pixel fraction 0.89–0.98; no image below 0.5; every feature finite.
- **Green cover method.** A fixed ExG threshold failed: at Lincoln TP3, with visible bare soil,
  99% of pixels had ExG > 0.05, while Scottsbluff scored low everywhere, so it tracked each
  site's colour balance. ExG − ExR > 0 (Meyer & Neto 2008, no threshold) separated soil and
  yellowed leaves better in a visual check. It counts any green plant, including weeds.
- **VARI** reaches |11| on dark pixels (denominator G + R − B ≈ 0); clipped to [−1, 1] per pixel.
- **Saturation** is rare: 52 images have > 1% saturated pixels (max 10.8%), 26 of them Scottsbluff TP2.
- **Scottsbluff UAV is inconsistent with its satellite data.** Median green cover is 0.21–0.32
  (other sites 0.78–0.99), and median GLI is 0.04–0.05 (others 0.13–0.22), while satellite NDVI
  shows a full canopy (0.78 at 80 DAP). The images have a pink/grey colour cast (reported by the
  authors); at TP3 the green mask misses most plants. Treat Scottsbluff UAV features as unreliable.

## Feature QC (M3, `scripts/feature_qc.py`)
Charts in `outputs/figures/feature_qc/` (numbers and UAV images only, shareable); tables in
`outputs/metrics/` (`feature_season_medians.csv`, `uav_vs_pleiades_agreement.csv`,
`feature_yield_spearman.csv`). All descriptive: no feature was chosen from them.

- **UAV vs satellite GLI on the same plots** (Pearson r, satellite date within 5 days of the
  flight): Lincoln 0.92 and 0.79, Ames 0.56–0.72, MOValley 0.68 and 0.65, Crawfordsville 0.33
  (one pair), Scottsbluff 0.13–0.51. Independent sensors agree where image quality is good,
  which confirms the pairing again.
- **Within-site Spearman r with yield** (best date per site, |r|): strongest at Lincoln and
  MOValley (≈ 0.6–0.7 for NDVI, NDRE, SAVI, UAV GLI), moderate at Ames (≈ 0.45–0.56), weak at
  Crawfordsville (≤ 0.39) and Scottsbluff (≤ 0.34). Same site ranking as the paper's within-site
  results. Best UAV dates are the latest flights (Ames r = 0.45 at 80 DAP, MOValley 0.60 at 103 DAP).

## ML dataset and frozen split (M4)
`scripts/build_splits.py` and `scripts/build_ml_dataset.py`; numbers from
`data/splits/split_manifest.json`, `outputs/metrics/ml_dataset_sources.csv` and
`outputs/metrics/ml_dataset_summary.json`.

- **Splits** cover all 2,131 model-ready plots. LOLO test folds: Ames 487, Crawfordsville 488,
  Lincoln 504, MOValley 163, Scottsbluff 489. Genotype folds within a site differ by at most 3
  plots (MOValley 32–33 per fold) despite the check hybrid repeated up to 29 times in one site.
- **Dataset:** 4,262 rows (2,131 plots × 2 cut-offs), 36 UAV + 60 satellite primary features,
  192 summary features. Every plot has at least one image of each modality before both cut-offs,
  so the common test set is all 2,131 plots.
- **Images used** (latest on or before the cut-off, days after planting):

  | Site | Mid (12 Aug): UAV / satellite | Early (28 Jul): UAV / satellite |
  |---|---|---|
  | Ames | 10 Aug, 79–80 / 10 Aug, 79–80 | 26 Jul, 64–65 / 23 Jul, 61–62 |
  | Crawfordsville | 11 Aug, 92 / 2 Aug, 83 | 26 Jul, 76 / 20 Jul, 70 |
  | Lincoln | 4 Aug, 74 / 6 Aug, 76 | 28 Jul, 67 / 18 Jul, 57 |
  | MOValley | 10 Aug, 103 / 8 Aug, 101 | 27 Jul, 89 / 21 Jul, 83 |
  | Scottsbluff | 12 Aug, 85 / 7 Aug, 80 | 22 Jul, 64 / 17 Jul, 59 |

- UAV and satellite images in one row are −2 to 10 days apart. All latest-image features are
  finite; the only missing values are the satellite `__change` columns at the early cut-off for
  Lincoln (one satellite image by 28 Jul; 504 rows).

## Location reconciliation (6 in abstract vs 5 in plot-level imagery)
- Six locations in the study: Scottsbluff, North Platte, Lincoln, Missouri Valley, Ames, Crawfordsville.
- North Platte appears **only** in `DateofCollection.xlsx`: it has no images and no ground-truth rows.
  This matches the README (excluded because of plot-segmentation issues).
- Usable locations for modelling: **Ames, Crawfordsville, Lincoln, MOValley, Scottsbluff**.
- Leave-one-location-out is feasible: the smallest site (MOValley, 163 labelled plots) still
  leaves about 1,970 training plots.

## Normalization rules (in `configs/dataset_maize_dryad.yaml`)
- Experiment labels are lower-cased and `Hyrbrids` (MOValley ground-truth typo) maps to `hybrids`.
  Image files use `Hybrids` (MOValley) and `hybrids` (Lincoln).
- `Missouri Valley` maps to `MOValley` in the dates workbook.
- Source columns are kept unchanged; normalized values go in new columns.

## Resolved with the paper (Shrestha et al., 2025)
Source: Shrestha et al. (2025), *Plants, People, Planet* 7:1011–1026,
https://doi.org/10.1002/ppp3.10613.

- **Lincoln's low yield is real.** The paper reports "intense weed pressure and drought" at Lincoln
  (mean 41, range 2–145 bu/acre). Keep the data unchanged; expect Lincoln to be the hardest held-out site.
- **Ames' two planting dates = two fields.** The 75 lb N plots were in a nearby field. Confirmed in the
  data: experiment 4233 (75 lb N) was planted 2022-05-23; 4231 (250 lb N) and 4232 (150 lb N) on 2022-05-22.
- **Site management (paper Table 1):** Scottsbluff irrigated (16.9 in); all other sites rain-fed.
  Nitrogen 75/150/225 lb/acre, except Ames (75/150/250) and MOValley (175 only).
- **Plots with solar panels were removed** from the paper's analysis. This probably explains why the
  paper's image counts (14,214 satellite, 7,107 UAV) are lower than the archive's (14,562 and 7,281).
- **UAV quality warning:** Scottsbluff and Ames UAV mosaics have colour-balance artifacts from changing
  light during flights. The repeatability of Scottsbluff image features was as low as 0.
- **Plot segmentation:** plot grids were drawn on the first registered UAV image and reused for every
  satellite time point at that site, so UAV and satellite crops share the same plot boundaries.

## Open issues
_Resolved in M2: Ames' 136 unlabelled images are border plots (see the manifest section)._

_Resolved in M4: irrigation and plot length are excluded from LOLO features (site identity);
nitrogen is kept as a context column for an M5 ablation (see `docs/decisions.md`)._

1. **Airbus rights**: `Satellite/FieldLevelImages` is © Airbus DS (2022); see `data_license_notes.md`.
2. **Solar panels in plots (found in M6).** At least 8 modelling plots at Scottsbluff have a solar
   panel standing in them (`solar_panel_plots` in `configs/dataset_maize_dryad.yaml`). They were found
   with a rough colour scan of the latest UAV image of every modelling plot, then checked by eye; no
   other site showed any, but the scan can miss some. The paper removed plots with panels: its image
   counts are 58 plots lower than the archive's. The 8 plots are 1.6% of Scottsbluff and remain in
   the frozen dataset and the M5 results. Semester 2: find all of them and rerun without them.
