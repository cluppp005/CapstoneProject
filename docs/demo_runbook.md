# Demo Runbook

_Milestone M7._ Exact steps to run the offline demo, plus the presentation script.

## Start
```bash
uv sync
uv run python scripts/run_demo.py
```

## 6-minute presentation flow
| Time | Action |
|---|---|
| 0:00-0:45 | Introduce yield prediction and the research question |
| 0:45-1:45 | Select a location/plot; inspect paired UAV + satellite images |
| 1:45-2:45 | Run prediction for a held-out plot |
| 2:45-3:45 | Reveal measured yield and prediction error |
| 3:45-5:00 | Compare UAV-only, satellite-only and fused test metrics |
| 5:00-6:00 | Split design, limitations and next-semester experiments |
