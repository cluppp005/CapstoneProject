# Data Dictionary

Column definitions, units and sources for the canonical tables.

| Table | One row represents | Minimum fields |
|---|---|---|
| `plots.parquet` | One ground-truth plot | plot_id, location, experiment_norm, range, row, genotype, plantingDate, yieldPerAcre, model_ready |
| `image_manifest.parquet` | One image for one plot, modality and time point | plot_id, modality, timepoint, acquisition_date, relative_path, width, height, bands, dtype, mask_status, source_id |
| `uav_features.parquet` | One plot x UAV acquisition | plot_id, acquisition_date, RGB stats, GLI/NGRDI/ExG/VARI, green_cover, valid_pixel_fraction |
| `pleiades_features.parquet` | One plot x satellite acquisition | plot_id, date, band stats, NDVI, NDRE, valid_pixel_fraction, padding_fraction |
| `weather_daily.parquet` | One location/grid cell x day | location_id, date, temperature, precipitation, radiation, source, grid_distance |
| `ml_dataset.parquet` | One model-ready plot x prediction cut-off | plot_id, location, genotype, cutoff, cutoff_date, uav_reliable, source dates, `uav__*`/`sat__*` features, yieldPerAcre |
| `data/splits/*.csv` | One model-ready plot | plot_id, location, genotype, fold |

## `image_manifest.parquet` (M2, `data/interim/manifests/`)
One row per plot image in the archive (21,843). Built by `scripts/build_image_manifest.py`.

| Column | Meaning |
|---|---|
| `plot_id` | `location-experiment_norm-range-row`, e.g. `Ames-4231-10-2` |
| `modality` | `uav` or `pleiades` |
| `location`, `experiment`, `range`, `row` | Parsed from the filename (`experiment` as written in the file) |
| `experiment_norm` | Lower-cased experiment with config aliases applied |
| `timepoint` | TP number from the filename; **not comparable across sites or modalities** |
| `acquisition_date` | From `DateofCollection.xlsx` `Sheet1` (location x modality x TP) |
| `days_after_planting` | `acquisition_date` minus the plot's own `plantingDate`; null if the plot has no label row |
| `archive_member` | Path inside `DataPublication_final.zip` |
| `file_size_bytes`, `extension`, `parse_issue` | From the zip listing |
| `width`, `height`, `band_count`, `dtype` | Image header |
| `color_mode` | UAV only: `RGB` or `RGBA` |
| `band_descriptions` | `|`-joined band names (GeoTIFF descriptions or PIL bands) |
| `crs`, `pixel_size`, `bounds`, `nodata` | Pléiades only; `bounds` = `left|bottom|right|top` in metres |
| `has_label_row`, `has_yield`, `model_ready` | Copied from `plots.parquet` |

## `pleiades_features.parquet` (M3, `data/processed/features/`)
One row per Pléiades plot image (14,562). Built by `scripts/extract_pleiades_features.py`.

| Column(s) | Meaning |
|---|---|
| `plot_id`, `location`, `experiment_norm`, `range`, `row`, `timepoint`, `acquisition_date`, `days_after_planting`, `has_yield`, `model_ready` | Copied from the manifest |
| `n_pixels`, `n_valid_pixels`, `valid_pixel_fraction`, `padding_fraction` | Mask QC (valid = any band ≠ 0) |
| `n_above_scale` | Valid band values above 10,000 (reflectance > 1); for the scale check |
| `low_valid` | `valid_pixel_fraction` below `masks.min_valid_pixel_fraction`; features are NaN |
| `<band>_<stat>` | Reflectance statistic over valid pixels; band ∈ red, green, blue, nir, rededge, deepblue; stat ∈ mean, median, std, p10, p90 |
| `<index>_<stat>` | Per-pixel index, then the same statistics; index ∈ ndvi, ndre, gndvi, savi, gli, ngrdi |
| `paper_sum_<layer>` | Sum over valid pixels of each band (reflectance) and index. **Encodes plot size; within-site replication only, not for LOLO models** |

## `uav_features.parquet` (M3, `data/processed/features/`)
One row per UAV plot image (7,281). Built by `scripts/extract_uav_features.py`.

| Column(s) | Meaning |
|---|---|
| IDs, `color_mode` | As in the manifest (`RGB` or `RGBA`) |
| `n_pixels`, `n_valid_pixels`, `valid_pixel_fraction`, `padding_fraction`, `low_valid` | Mask QC (valid = alpha > 0, or any RGB > 0 without alpha) |
| `saturated_fraction` | Valid pixels with any channel at 255 |
| `<layer>_<stat>` | layer ∈ red, green, blue (scaled 0–1), gli, ngrdi, exg, vari (clipped ±1); stat ∈ mean, median, std, p10, p90 |
| `green_cover` | Share of valid pixels with ExG − ExR > 0 (crop and weeds) |
| `exg_gradient` | Mean absolute neighbour difference of ExG (texture; depends on pixel size) |
| `paper_sum_<layer>` | Sums for red, green, blue, gli, ngrdi. **Within-site replication only** |

## `plots.parquet` (M2, `data/interim/manifests/`)
One row per ground-truth row with a complete plot key (2,275). All source columns are kept, plus
`experiment_norm`, `plot_id`, `n_uav_timepoints`, `n_pleiades_timepoints`, `has_yield`,
`all_timepoints_both_modalities` and `model_ready` (= has yield and every time point of both modalities).

## `ml_dataset.parquet` (M4, `data/processed/datasets/`)
One row per model-ready plot × prediction cut-off (2,131 × 2 = 4,262 rows). Built by
`scripts/build_ml_dataset.py` from `configs/ml_dataset.yaml`. Only images acquired **on or before**
the cut-off date are used. Which columns are features is defined **only** by
`ml_dataset_features.json` (same folder); models must read their columns from it.

| Column(s) | Meaning |
|---|---|
| `plot_id`, `location` | Plot key and site |
| `cutoff`, `cutoff_date`, `is_primary_cutoff` | `mid` = 2022-08-12 (primary), `early` = 2022-07-28 |
| `uav_reliable` | False for locations in `uav_unreliable_locations` (Scottsbluff: colour cast) |
| `genotype`, `experiment_norm`, `nitrogenTreatment`, `poundsOfNitrogenPerAcre` | Context from `plots.parquet`; **not features** (nitrogen only as an M5 ablation) |
| `uav_source_date`, `uav_source_dap`, `uav_n_images` | Date and days after planting of the latest UAV image used; images on or before the cut-off |
| `sat_source_date`, `sat_source_dap`, `sat_n_images` | Same for Pléiades |
| `uav_sat_gap_days` | `uav_source_date − sat_source_date` (−2 to 10 days) |
| `uav__<feature>`, `sat__<feature>` | **Primary features** (groups `uav_latest`, 36; `sat_latest`, 60): the M3 feature from the latest image on or before the cut-off |
| `<prefix>__<feature>__mean` | Mean over all images on or before the cut-off (groups `*_summary`) |
| `<prefix>__<feature>__change` | Latest minus first image (groups `*_summary`); **NaN when only one image** (Lincoln satellite at the early cut-off, 504 rows) |
| `yieldPerAcre` | Target, unchanged (bu/acre at 15.5% moisture); last column, never a feature |

Never in the dataset as features: `paper_sum_*`, `exg_gradient`, image QC columns, `timepoint`,
image dates and DAP, irrigation, plot length, anthesis, GDD and stand count.

## `data/splits/` (M4)
`lolo.csv`, `genotype_kfold.csv`, `random_kfold.csv`: one row per model-ready plot with `plot_id`,
`location`, `genotype` and `fold` (the fold in which the plot is a test plot; `lolo.csv` also has
`test_location`). `split_manifest.json` holds the seed, counts and SHA-256 of each file. See the
"Frozen split" section of `docs/evaluation_protocol.md`.
