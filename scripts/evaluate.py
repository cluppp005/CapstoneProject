"""Compute metrics from saved predictions, per location and pooled; check the common test set.

Milestone: M5
Needs outputs/predictions/predictions.parquet (train_baselines.py). Metrics are computed only
from that file, so they can always be regenerated without retraining.

Outputs (--out-dir, default outputs/metrics):
  metrics.csv            one row per run x location, plus SITE_MEAN (unweighted mean of the
                         per-location metrics) and ALL (pooled over test plots)
  metrics.json           the same records with metadata (source file SHA-256, metric notes)
  model_comparison.csv   wide table per site set x cut-off: RMSE, Pearson r and its
                         square per location for every modality x model

Usage:
  uv run python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.evaluation.metrics import check_predictions, metrics_table

RUN = ["site_set", "cutoff", "modality", "model", "variant"]
NOTES = {
    "r2": "scikit-learn coefficient of determination (can be negative)",
    "pearson_r": "Pearson r; check its sign, squaring hides a negative correlation",
    "pearson_r2": "squared Pearson r: the source paper's 'R2'; ignores bias and sign",
    "spearman_r": "rank correlation within the group",
    "bias": "mean of prediction minus truth (bu/acre)",
    "SITE_MEAN": "unweighted mean of the per-location metrics",
    "ALL": "pooled over all test plots; mixes site levels",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--predictions", type=Path, help="Defaults to runs.out_dir/predictions.parquet"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metrics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    path = args.predictions or Path(cfg["runs"]["out_dir"]) / "predictions.parquet"
    if not path.is_file():
        sys.exit(f"Missing {path}. Run scripts/train_baselines.py first.")
    preds = pd.read_parquet(path)
    if "variant" not in preds.columns:  # predictions from before ablations existed
        preds["variant"] = "latest"
    check_predictions(preds, within=["site_set", "cutoff"], across=["modality", "model", "variant"])

    table = metrics_table(preds, by=RUN)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "metrics.csv", index=False)
    payload = {
        "source": path.as_posix(),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "unit": "bu/acre",
        "notes": NOTES,
        "records": json.loads(table.to_json(orient="records")),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")

    # pivot (not pivot_table): one cell per existing run, no invented combinations.
    wide = table.pivot(index=RUN, columns="location", values=["rmse", "pearson_r", "pearson_r2"])
    wide.columns = [f"{metric}__{loc}" for metric, loc in wide.columns]
    wide.reset_index().to_csv(args.out_dir / "model_comparison.csv", index=False)

    core = table[table["variant"] == "latest"]
    for (site_set, cutoff), grp in core.groupby(["site_set", "cutoff"], sort=False):
        print(f"\n== {site_set}, cut-off {cutoff} ==")
        for metric, digits in (("rmse", 1), ("pearson_r", 2)):
            piv = grp.pivot(index=["modality", "model"], columns="location", values=metric)
            print(f"-- {metric}")
            print(piv.round(digits).to_string())

    site_means = table[table["location"] == "SITE_MEAN"]
    ablated = site_means[site_means["variant"] != "latest"]
    if len(ablated):
        keys = ablated[["site_set", "cutoff", "model"]].drop_duplicates()
        ab = site_means.merge(keys, on=["site_set", "cutoff", "model"])
        print("\n== Ablations: site means of the selected model (primary cut-off, all sites) ==")
        for metric, digits in (("rmse", 1), ("pearson_r", 3)):
            print(f"-- {metric}")
            print(ab.pivot(index="modality", columns="variant", values=metric).round(digits))
    print(f"\nMetrics -> {args.out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
