# Decision Log

| Date | Decision | Rationale | Owner |
|---|---|---|---|
| 2026-12-11 | UAV green cover = share of pixels with ExG − ExR > 0 | A fixed ExG threshold tracked each site's colour balance; ExGR needs no threshold and looked best in a visual check. Named `green_cover` because it counts weeds | Team |
| 2026-12-11 | VARI clipped to [−1, 1] per pixel | Denominator G + R − B ≈ 0 on dark pixels gives \|VARI\| up to 11 | Team |
| 2026-12-11 | `paper_sum_` group includes index sums | The paper's 36 satellite / 15 UAV features are mean, median and sum of bands and indices | Team |
| 2026-12-11 | Scottsbluff UAV features flagged unreliable, not removed | Colour cast: green cover 0.21–0.32 vs a full canopy in satellite NDVI; UAV–satellite agreement r 0.13–0.51. Decide handling in M4/M5 (e.g. report with and without) | Team |
| 2026-12-11 | Pléiades values = reflectance × 10,000; SAVI kept | Only 0.005% of valid values exceed 1 after scaling (allowed 0.1%); band p99 reflectances 0.09–0.54 | Team |
| 2026-12-11 | Per-band sums only in a separate `paper_sum_` group | Sum = mean × plot pixels; plot size differs by site, so sums encode site identity under LOLO. Kept for within-site replication of Shrestha et al. | Team |
| 2026-12-11 | Pléiades features: 5 stats (mean, median, std, p10, p90) × 6 bands and × 6 indices (NDVI, NDRE, GNDVI, SAVI, GLI, NGRDI) | Covers the paper's indices; robust stats over valid pixels only; no cross-plot normalisation in M3 | Team |
| 2026-12-11 | M2 gate passed; modelling set = 2,131 `model_ready` plots | Manifest covers all 21,843 plot images with dates; every labelled plot has all 3 UAV and 6 Pléiades images; visual QC and band check passed (PR #1) | Team |
| 2026-12-11 | Pléiades band order confirmed spectrally | Mid-season median NIR/Red is 8–13 at every site and falls to ~2 at senescence; Green > Red over canopy (`pleiades_band_check.csv`) | Team |
| 2026-12-11 | Valid pixels: UAV alpha > 0 (RGBA) or any RGB > 0 (RGB); Pléiades any band ≠ 0 | Matches the zero-padding convention; alpha and zero-RGB disagree on ≤ 0.13% of pixels in the QC sample | Team |
| 2026-12-11 | Pléiades band order = Red, Green, Blue, NIR, RedEdge, DeepBlue | Read from the GeoTIFF band descriptions of all 14,562 plot TIFs (M2); the earlier config guess (NIR first) was wrong | Team |
| 2026-12-11 | `plot_id` = `location-experiment_norm-range-row` (e.g. `Ames-4231-10-2`) | Readable, deterministic, built from the verified plot key | Team |
| 2026-12-11 | Ames and Scottsbluff unlabelled images stay in the manifest, flagged `has_label_row = False` | They are border/filler plots; keeping them documents the gap and they are dropped by `model_ready` | Team |
| 2026-11-28 | Keep Lincoln plots unchanged | Paper confirms its low yield came from weed pressure and drought, not a data error | Team |
| 2026-11-28 | Report squared Pearson r next to R² | The paper's "R²" is the squared Pearson correlation; we need it to compare against their numbers | Team |
| 2026-11-28 | Contribution = joint UAV + satellite model, trained on several sites, tested on an unseen site | The paper models each image type separately and transfers from one site to one other; it never combines modalities | Team |
| 2026-11-23 | Plot key = location + experiment + range + row | Only unique combination in the ground truth (M1 audit) | Team |
| 2026-11-23 | Use actual dates / days after planting, not TP numbers | TP numbers differ by site and modality (up to 30 days apart) | Team |
| 2026-11-21 | Bundled satellite modality is Pleiades Neo, not Sentinel-2 | Dataset README; Sentinel-2 is optional Semester 2 work | Team |
| 2026-11-21 | Streamlit for the Semester 1 demo | Fastest route to an offline plot explorer | Team |
| 2026-11-21 | LOLO as primary evaluation | Tests transfer to unseen trial environments | Team |
