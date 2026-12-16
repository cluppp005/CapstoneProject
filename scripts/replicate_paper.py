"""Replicate the source paper's within-site result: their features, Random Forest, genotype folds.

Milestone: M5
A validation of the pipeline, not a result of ours: the site is seen in training, only the
hybrids are new. Needs the M3 feature tables, plots.parquet and data/splits/genotype_kfold.csv.

Outputs:
  outputs/metrics/paper_replication.csv               ours next to the published squared Pearson r
  outputs/predictions/paper_replication.parquet       out-of-fold predictions

Usage:
  uv run python scripts/replicate_paper.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.evaluation.replication import paper_features, run_within_site, squared_r
from agrifusion.evaluation.splits import read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/processed/features"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metrics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rep = cfg["paper_replication"]
    plots = pd.read_parquet(args.manifest_dir / "plots.parquet").set_index("plot_id")
    folds = read_split(Path(cfg["split"]["out_dir"]) / "genotype_kfold.csv")
    tables, preds = [], []
    for modality, published in rep["published_r2"].items():
        raw = pd.read_parquet(args.feature_dir / f"{modality}_features.parquet")
        feats = paper_features(raw, rep["n_timepoints"])
        p = run_within_site(
            feats, plots["yieldPerAcre"], folds, rep["params"], cfg["split"]["random_seed"]
        )
        t = squared_r(p)
        t.insert(0, "modality", modality)
        t["n_features"] = feats.shape[1]
        t["r2_published"] = t["location"].map(published)
        t["difference"] = t["r2_pooled_folds"] - t["r2_published"]
        tables.append(t)
        preds.append(p.assign(modality=modality))
    table = pd.concat(tables, ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "paper_replication.csv", index=False)
    pd.concat(preds).to_parquet(Path(cfg["runs"]["out_dir"]) / "paper_replication.parquet")
    print(table.round(2).to_string(index=False))
    print(table.groupby("modality")["difference"].agg(["mean", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
