# Dataset Audit

_Milestone M1._ The figures below are copied from the output of `scripts/inspect_archive.py` and
`scripts/audit_ground_truth.py` (written to `outputs/metrics/`). Re-run the scripts to regenerate them;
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
1. **Ames' 136 unlabelled images**: confirm they are border/filler plots and not a join problem
   (M2 image manifest). The paper lists 672 Ames plots, 652 of them experimental.
2. **`irrigationProvided`, `plotLength` and nitrogen fields** are management covariates; decide in M4
   whether to use them. Irrigation and plot length are nearly constant within a site, so in a
   leave-one-location-out split they mostly encode site identity.
3. **Airbus rights**: `Satellite/FieldLevelImages` is © Airbus DS (2022); see `data_license_notes.md`.
