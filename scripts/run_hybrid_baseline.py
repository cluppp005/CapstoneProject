"""Leave-one-location-out baseline from hybrid identity, alone and added to the image features.

Milestone: M5
Answers: do the images add anything beyond knowing which hybrid a plot holds? Needs the ML dataset
and the frozen splits. Primary cut-off, every site set and modality set.

Output: outputs/predictions/hybrid_predictions.parquet (same schema as predictions.parquet)

Usage:
  uv run python scripts/run_hybrid_baseline.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.evaluation.hybrid import run_lolo_hybrid
from agrifusion.evaluation.metrics import metrics_table
from agrifusion.evaluation.splits import exclude_locations, read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset-config", default="configs/ml_dataset.yaml")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/datasets"))
    parser.add_argument("--out-dir", type=Path, help="Defaults to runs.out_dir in the config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    out_dir = args.out_dir or Path(cfg["runs"]["out_dir"])
    seed = cfg["split"]["random_seed"]
    spec = json.loads((args.dataset_dir / "ml_dataset_features.json").read_text(encoding="utf-8"))
    cutoff = next(c["name"] for c in spec["cutoffs"] if c["primary"])
    data = pd.read_parquet(args.dataset_dir / dcfg["out_name"])
    data = data[data["cutoff"] == cutoff]
    lolo = read_split(Path(cfg["split"]["out_dir"]) / "lolo.csv")
    prefix = {key: m["prefix"] for key, m in dcfg["modalities"].items()}

    runs = []
    for site_set in cfg["runs"]["site_sets"]:
        drop = [] if site_set == "all" else cfg["sensitivity"][site_set]["exclude_locations"]
        folds = exclude_locations(lolo, drop)
        jobs = [("none", "hybrid_mean", [])]
        for mods in cfg["comparison"]["modality_sets"]:
            names = [cfg["runs"]["feature_group"].format(prefix=prefix[m]) for m in mods]
            feats = [c for n in names for c in spec["feature_groups"][n]]
            jobs.append(("+".join(mods), "ridge_hybrid", feats))
        for modality, model, feats in jobs:
            preds = run_lolo_hybrid(
                data, folds, feats, spec["target"], model, cfg["hybrid_baseline"]["alpha"], seed
            )
            keys = (site_set, cutoff, modality, model, "latest")
            for i, (k, v) in enumerate(
                zip(("site_set", "cutoff", "modality", "model", "variant"), keys, strict=True)
            ):
                preds.insert(i, k, v)
            runs.append(preds)
    out = pd.concat(runs, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "hybrid_predictions.parquet", index=False)
    table = metrics_table(out, by=["site_set", "modality", "model"])
    for metric in ("pearson_r", "rmse"):
        wide = table.pivot(
            index=["site_set", "modality", "model"], columns="location", values=metric
        )
        print(f"-- {metric}\n{wide.round(2).to_string()}")


if __name__ == "__main__":
    main()
