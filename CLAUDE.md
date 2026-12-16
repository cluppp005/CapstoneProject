# AgriFusion

NTUST capstone (two students). Predict final grain yield (`yieldPerAcre`) of individual hybrid-maize
research plots from paired plot-level **UAV RGB** and **Pléiades Neo** satellite images
(Dryad DOI `10.5061/dryad.905qftttm`). The bundled satellite modality is Pléiades Neo, **not** Sentinel-2.

Semester 1 goal: an offline Streamlit demo. Select a held-out plot, view its paired images, get a real
model prediction, and compare UAV-only vs satellite-only vs fused models on the same leave-one-location-out
test plots. Advanced models, weather and Sentinel-2 are Semester 2.

## Status
- M0–M6 are done: repo, dataset audit, plot-to-image manifest, UAV and Pléiades features, ML
  dataset (`ml_dataset.parquet`, cut-offs 12 Aug and 28 Jul 2022) and frozen splits
  (`data/splits/`, hashes in `docs/evaluation_protocol.md`). Selected/demo model = Ridge
  (fused, 12 Aug) in `outputs/models/demo/`; card in `outputs/model_cards/demo_model.md`.
  The Streamlit demo reads only the local bundle `data/processed/demo/` (`docs/demo_runbook.md`).
  **Next: M7**, rehearsal and hardening, including a clean install on the second laptop.
- Claims to keep honest: fused ≈ satellite-only in ranking, images alone do not beat the hybrid-only
  baseline, and bu/acre at an unseen site is no better than the training median. The demo must say
  so.
- Human handoff (goals, decisions, open questions, next steps):
  https://claude.ai/artifact/GusrL4RovtpZpn4dvM5Lcv
- Milestones M0–M7 are gates, not weeks: do not start models or UI before the data path for the
  current milestone works and is tested.

## Read first
- `docs/dataset_audit.md`: every verified fact about the data, plus open issues. Source of truth.
- `docs/decisions.md`: decision log; append to it when a decision is made.
- `docs/report_notes.md`: report-ready notes per milestone (method, why, results, limits,
  figure list). Update it in the last pull request of every milestone.
- `docs/evaluation_protocol.md`: split and leakage rules.
- `configs/dataset_maize_dryad.yaml`: archive checksum, file names, target unit, name-normalization rules.
- The full project plan (`AgriFusion_Technical_Project_Plan_v2_Demo_Focused.docx`) is gitignored and may
  not exist in your clone; ask the user if you need it.

## Commands
```bash
uv sync                                          # install from uv.lock
uv run pytest                                    # expect 167 passed (6 skip without data/)
uv run ruff check . && uv run ruff format .      # lint + format (line length 100)
uv run python scripts/inspect_archive.py         # M1: archive inventory
uv run python scripts/audit_ground_truth.py      # M1: labels, dates, coverage
uv run python scripts/build_image_manifest.py    # M2: manifest + plots table (~2 min)
uv run python scripts/preview_plot_pairs.py      # M2: QC figures + band check (~30 s)
uv run python scripts/extract_pleiades_features.py  # M3: satellite features (~2.5 min)
uv run python scripts/extract_uav_features.py    # M3: UAV features (~15 min)
uv run python scripts/feature_qc.py              # M3: feature charts + sanity tables
uv run python scripts/build_splits.py            # M4: frozen LOLO/genotype/random folds (s)
uv run python scripts/build_ml_dataset.py        # M4: plot x cut-off dataset (s)
uv run python scripts/train_baselines.py         # M5: LOLO runs + demo model (~16 min, background)
uv run python scripts/evaluate.py                # M5: metrics from saved predictions
uv run python scripts/run_hybrid_baseline.py     # M5: hybrid-only and images + hybrid
uv run python scripts/replicate_paper.py         # M5: paper's within-site result
uv run python scripts/error_analysis.py          # M5: intervals, figures, model card (run last)
uv run python scripts/build_demo_bundle.py       # M6: images, features, models for the demo (s)
uv run python scripts/run_demo.py                # M6: start the demo on localhost:8501
```
On Windows, `uv` may be missing from the Bash tool's PATH; use `~/.local/bin/uv.exe` there.
Add dependencies with `uv add <pkg>` (never edit versions by hand) and commit `uv.lock`.

## Local data
- The Dryad zip (`DataPublication_final.zip`, 3.2 GB) lives **outside the repo**. Its path is
  `AGRIFUSION_ARCHIVE` in `.env` (gitignored, per machine). Copy `.env.example` to create it; never
  put real paths in `.env.example`.
- Scripts read members **directly from the zip**; do not extract the whole archive unless a milestone
  requires it. Extracted or derived data goes under `data/` (gitignored); results under `outputs/`.
- Path resolution in scripts: `--archive` flag → `AGRIFUSION_ARCHIVE` (via `agrifusion.settings.env_path`)
  → config `paths.raw_dir`.

## Code map
| Path | What it holds |
|---|---|
| `src/agrifusion/settings.py` | Dependency-free `.env` loader: `load_env()`, `env_path(key)` |
| `src/agrifusion/data/archive.py` | Zip listing, plot-image path parsing (`parse_member`, `list_archive`), `sha256_of` |
| `src/agrifusion/data/ground_truth.py` | `PLOT_KEY`, `load_ground_truth`, `normalize_experiment`, `load_collection_dates`, `add_days_after_planting` |
| `src/agrifusion/data/manifest.py` | `make_plot_id`, `image_table`, `attach_dates`, `read_image_header`, `plots_table`, `missing_image_report` |
| `src/agrifusion/imagery/readers.py` | `read_uav`, `read_pleiades` → `PlotImage` (bands × H × W, valid mask); reuse in M3 |
| `src/agrifusion/imagery/preview.py` | QC sample selection, display stretch, `plot_figure` |
| `src/agrifusion/features/indices.py` | Per-pixel indices (NDVI, NDRE, GNDVI, SAVI, GLI, NGRDI, ExG, VARI); zero denominator → NaN |
| `src/agrifusion/features/stats.py` | `masked_stats`: statistics over valid, finite pixels |
| `src/agrifusion/features/extract.py` | `pleiades_features`, `uav_features`, `green_mask`: one image → one feature row |
| `src/agrifusion/features/qc.py` | Seasonal medians, UAV–satellite date pairing, within-site correlations, QC charts |
| `src/agrifusion/data/ml_dataset.py` | `parse_cutoffs`, `feature_columns`, `aggregate_modality`, `build_ml_dataset`, `validate_ml_dataset`, `check_feature_names` |
| `src/agrifusion/evaluation/splits.py` | `lolo_folds`, `genotype_folds`, `random_folds`, `validate_folds`, `train_test_masks`, `exclude_locations` |
| `src/agrifusion/models/registry.py` | `make_pipeline(name, params, seed)`: naive, Ridge, Random Forest, XGBoost pipelines |
| `src/agrifusion/evaluation/cv.py` | `run_lolo` (outer LOLO), `fit_tuned` (inner leave-one-site-out grid search), `select_by_inner_score` |
| `src/agrifusion/evaluation/metrics.py` | `regression_metrics`, `metrics_table` (per site, SITE_MEAN, ALL), `check_predictions` |
| `src/agrifusion/evaluation/hybrid.py` | `hybrid_effect`, `out_of_site_effect`, `run_lolo_hybrid` |
| `src/agrifusion/evaluation/replication.py` | `paper_features`, `run_within_site`, `squared_r` |
| `src/agrifusion/evaluation/analysis.py` | `bootstrap_site_mean_r`, `partial_r`, `level_and_spread_error`, M5 figures |
| `src/agrifusion/app/bundle.py` | Demo bundle: image rendering, `write_manifest`, `DemoBundle` (`predict`, `reveal`, `reveal_site`, `result`) |
| `src/agrifusion/app/views.py` | Demo wording, tables and Altair charts: `describe_rank`, `ranking_verdict`, `difference_statement`, `comparison_table`, `site_scatter` |
| `scripts/` | Thin CLI entry points, one per pipeline step; unimplemented ones raise `NotImplementedError` |
| `app/streamlit_app.py` | Demo page layout and state only; `.streamlit/config.toml` keeps it on localhost |
| `tests/` | `test_archive.py`, `test_ground_truth.py`, `test_ids_and_dates.py`, `test_masks.py`, `test_preview.py` (M2), `test_spectral_indices.py`, `test_features.py`, `test_feature_qc.py` (M3), `test_splits.py`, `test_no_future_features.py` (M4), `test_metrics.py`, `test_cv.py`, `test_hybrid_and_analysis.py` (M5), `test_demo_bundle.py`, `test_demo_app.py` (M6; shared fake bundle in `conftest.py`), smoke test |

## Conventions
- Logic goes in `src/agrifusion/` with unit tests; scripts only parse args, load config, call functions
  and write outputs. Notebooks are for exploration only.
- Scripts take `--config` and `--out-dir` (as `inspect_archive.py` and `audit_ground_truth.py` do;
  the stubs only have `--config` so far) and write CSV/JSON/Parquet to `outputs/` or `data/`.
- Keep source columns unchanged; put normalized values in new columns (e.g. `experiment_norm`).
- Data fixes (typos, aliases, plausible ranges) live in the YAML config, not hard-coded.
- Never hard-code counts or location lists; derive them from the archive.
- Docs report numbers produced by scripts; if a doc and script output disagree, the script wins.

## Data facts that affect code
- **Plot key = `location + experiment_norm + range + row`**, as `plot_id` `Ames-4231-10-2`. `range + row` alone is not unique;
  the CSV `index` column is not an ID.
- Image filenames: `<Location>-TP<n>-<experiment>_<range>_<row>.<png|tif>` under
  `<UAV|Satellite>/<Location>/TP<n>/`. `Satellite/FieldLevelImages` are not plot images.
- 5 usable locations: Ames, Crawfordsville, Lincoln, MOValley, Scottsbluff. North Platte is only in
  `DateofCollection.xlsx`.
- Normalize experiments to lower case and map `Hyrbrids` → `hybrids`; map `Missouri Valley` →
  `MOValley` in the dates workbook. Use only `Sheet1` of `DateofCollection.xlsx`.
- UAV has TP1–3, Pléiades TP1–6. TP numbers are **not** comparable across sites or modalities
  (same-numbered TPs up to 30 days apart): always use actual dates / days after planting.
- Target `yieldPerAcre` is bu/acre at 15.5% moisture. Lincoln's mean yield (41) is far below the other
  sites (130–165) because of weed pressure and drought (per the paper); keep it, never drop or rescale it.
- Metrics: the source paper's "R²" is squared Pearson r. Report it next to scikit-learn's R² and
  label which is which (see `docs/evaluation_protocol.md` for the paper's baseline numbers).
- Images contain zero padding outside the plot polygon; treat it as missing, not as signal (M3).
- Pléiades band order is **Red, Green, Blue, NIR, RedEdge, DeepBlue** (GeoTIFF descriptions, checked
  spectrally), uint16,
  nodata 0. UAV PNGs are a mix of RGB and RGBA; handle both.
- Use `model_ready` from `plots.parquet` / the manifest to select modelling plots (2,131).
- Models take feature columns **only** from `ml_dataset_features.json` groups; primary groups are
  `uav_latest` and `sat_latest`. Folds come only from `data/splits/` (never re-split in M5).
- Pléiades values are reflectance × 10,000 (checked). `paper_sum_*` features encode plot size, so
  site identity: never use them in LOLO models.
- Scottsbluff UAV features are unreliable (colour cast; green cover 0.2–0.3 under a full canopy).
  Report results with and without them; do not silently drop the site.

## Scientific rules (never break)
- All records of a plot stay in one split. Leave-one-location-out is the primary evaluation;
  random splits are diagnostic only and never called generalization.
- Fit scalers, imputation, feature selection and hyperparameters on training data only.
- No yield, harvest-derived or post-cut-off inputs; flowering-time fields count as future data for
  early prediction.
- Compare modalities on the identical test plots.

## Never commit
The zip, anything under `data/` or `outputs/` (except `.gitkeep` and model-card `.md`), `.env`,
model checkpoints, or Airbus satellite imagery (© Airbus DS 2022: do not redistribute raw or derived
satellite images).

## Git
- From M2 on: one branch and pull request per task, reviewed by the other student.
- Run `uv run pytest` and `uv run ruff check .` before every commit.
- Commit messages start with the milestone, e.g. `M2: Add image manifest builder`.
