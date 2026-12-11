# Data Dictionary

Column definitions, units and sources for the canonical tables.

| Table | One row represents | Minimum fields |
|---|---|---|
| `plots.parquet` | One labelled plot | plot_id, location_id, field_id, row, column, hybrid_id, planting_date, yield_per_acre |
| `image_manifest.parquet` | One image for one plot, modality and time point | plot_id, modality, timepoint, acquisition_date, relative_path, width, height, bands, dtype, mask_status, source_id |
| `uav_features.parquet` | One plot x UAV acquisition | plot_id, date, RGB stats, ExG/VARI, texture, valid_pixel_fraction, embedding_ref |
| `pleiades_features.parquet` | One plot x satellite acquisition | plot_id, date, band stats, NDVI, NDRE, valid_pixel_fraction, padding_fraction |
| `weather_daily.parquet` | One location/grid cell x day | location_id, date, temperature, precipitation, radiation, source, grid_distance |
| `ml_dataset.parquet` | One plot x prediction cut-off | plot_id, location_id, hybrid_id, cutoff_date, modality_flags, features, target_yield |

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
| `paper_sum_<band>` | Sum of reflectance over valid pixels. **Encodes plot size; within-site replication only, not for LOLO models** |

## `plots.parquet` (M2, `data/interim/manifests/`)
One row per ground-truth row with a complete plot key (2,275). All source columns are kept, plus
`experiment_norm`, `plot_id`, `n_uav_timepoints`, `n_pleiades_timepoints`, `has_yield`,
`all_timepoints_both_modalities` and `model_ready` (= has yield and every time point of both modalities).
