# AgriFusion

**Multimodal UAV and Satellite Data Fusion for Maize Yield Prediction**
Capstone Project 2026 (NTUST) by Mathias Drews and Juan Benegas.

AgriFusion predicts final grain yield (`yieldPerAcre`) for individual hybrid-maize research plots
from paired plot-level **UAV RGB** images and **Pléiades Neo** multispectral satellite images
(the bundled satellite modality is Pléiades Neo, *not* Sentinel-2).

## Semester 1 goal
An offline Streamlit demo where you select a held-out plot, inspect its paired UAV and satellite
images, get a real model prediction, and compare UAV-only, satellite-only and fused models on a
leakage-resistant test set (leave-one-location-out).

## Dataset
Shrestha, N. et al. (2024). *Crop performance, aerial, and satellite data from multistate maize
yield trials.* Dryad. DOI [10.5061/dryad.905qftttm](https://doi.org/10.5061/dryad.905qftttm)
(`DataPublication_final.zip`, about 3.2 GB).

> Raw data is **not** in Git. Satellite imagery is © Airbus DS (2022), so do not redistribute raw
> or derived satellite imagery. See [docs/data_license_notes.md](docs/data_license_notes.md).

## Setup
Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync              # creates .venv and uv.lock
uv run pytest        # smoke test
cp .env.example .env # then set AGRIFUSION_ARCHIVE to the zip's full path
```

Download `DataPublication_final.zip` (3.2 GB) from Dryad and keep it anywhere outside the repo.
**Do not unzip it:** the scripts read images directly from the zip. Point `AGRIFUSION_ARCHIVE` in
`.env` at it (or pass `--archive`), then check it against the SHA-256 in
`configs/dataset_maize_dryad.yaml`:

```bash
sha256sum /path/to/DataPublication_final.zip
uv run python scripts/inspect_archive.py        # verifies the archive and writes an inventory
```

## Pipeline
| Step | Command | Milestone |
|---|---|---|
| Archive inventory | `uv run python scripts/inspect_archive.py` | M1 |
| Ground-truth audit | `uv run python scripts/audit_ground_truth.py` | M1 |
| Plot-to-image manifest | `uv run python scripts/build_image_manifest.py` | M2 |
| Visual QC pairs | `uv run python scripts/preview_plot_pairs.py` | M2–M3 |
| UAV features | `uv run python scripts/extract_uav_features.py` | M3 |
| Pléiades features | `uv run python scripts/extract_pleiades_features.py` | M3 |
| Feature QC charts | `uv run python scripts/feature_qc.py` | M3 |
| Frozen CV splits | `uv run python scripts/build_splits.py` | M4 |
| ML dataset | `uv run python scripts/build_ml_dataset.py` | M4 |
| Baselines | `uv run python scripts/train_baselines.py` | M5 |
| Evaluation | `uv run python scripts/evaluate.py` | M5 |
| Hybrid baseline | `uv run python scripts/run_hybrid_baseline.py` | M5 |
| Paper replication | `uv run python scripts/replicate_paper.py` | M5 |
| Error analysis and model card | `uv run python scripts/error_analysis.py` | M5 |
| Demo bundle | `uv run python scripts/build_demo_bundle.py` | M6 |
| Demo | `uv run python scripts/run_demo.py` | M6–M7 |

## Repository layout
```
configs/        YAML configs (dataset, image processing, evaluation, experiments)
data/           local only, gitignored: raw/ (immutable), interim/, processed/, splits/
docs/           audit, data dictionary, evaluation protocol, decisions, license notes, runbook
notebooks/      exploration only; repeatable code goes in src/ and scripts/
outputs/        figures, metrics, model cards (large artifacts gitignored)
scripts/        pipeline entry points
src/agrifusion/ data, imagery, features, models, evaluation, app
app/            Streamlit demo
tests/          pytest suite (IDs/dates, masks, indices, splits, leakage)
```

## Current status
Milestones **M0–M6** done (repository, dataset audit, plot-to-image manifest, image features,
ML dataset and frozen leave-one-location-out split, baseline models and error analysis, offline
Streamlit demo). Next: **M7**, rehearsing and hardening the demo. To run the demo, follow
[docs/demo_runbook.md](docs/demo_runbook.md); see [docs/decisions.md](docs/decisions.md) for the
decision log.
