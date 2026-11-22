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
