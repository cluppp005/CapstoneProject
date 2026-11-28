# Decision Log

| Date | Decision | Rationale | Owner |
|---|---|---|---|
| 2026-11-28 | Keep Lincoln plots unchanged | Paper confirms its low yield came from weed pressure and drought, not a data error | Team |
| 2026-11-28 | Report squared Pearson r next to R² | The paper's "R²" is the squared Pearson correlation; we need it to compare against their numbers | Team |
| 2026-11-28 | Contribution = joint UAV + satellite model, trained on several sites, tested on an unseen site | The paper models each image type separately and transfers from one site to one other; it never combines modalities | Team |
| 2026-11-23 | Plot key = location + experiment + range + row | Only unique combination in the ground truth (M1 audit) | Team |
| 2026-11-23 | Use actual dates / days after planting, not TP numbers | TP numbers differ by site and modality (up to 30 days apart) | Team |
| 2026-11-21 | Bundled satellite modality is Pleiades Neo, not Sentinel-2 | Dataset README; Sentinel-2 is optional Semester 2 work | Team |
| 2026-11-21 | Streamlit for the Semester 1 demo | Fastest route to an offline plot explorer | Team |
| 2026-11-21 | LOLO as primary evaluation | Tests transfer to unseen trial environments | Team |
