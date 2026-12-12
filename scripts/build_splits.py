"""Build and freeze the cross-validation folds for all model-ready plots.

Milestone: M4
Needs data/interim/manifests/plots.parquet (run build_image_manifest.py first).

Outputs (--out-dir, default from configs/evaluation.yaml: data/splits):
  lolo.csv              leave-one-location-out: fold = held-out location (primary)
  genotype_kfold.csv    genotype folds within each location (paper comparison)
  random_kfold.csv      random folds within each location (diagnostic only)
  split_manifest.json   seed, counts per location and fold, SHA-256 of every file

Each CSV has one row per plot: plot_id, location, genotype, fold (the fold in which the plot is a
test plot). The split is frozen: if a file already exists with different content the script stops,
unless --force is given. Rebuilding from the same plots and seed gives byte-identical files.

Usage:
  uv run python scripts/build_splits.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.evaluation.splits import (
    fold_counts,
    genotype_folds,
    lolo_folds,
    plot_ids_digest,
    random_folds,
    split_to_csv_bytes,
    validate_folds,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--out-dir", type=Path, help="Defaults to split.out_dir in the config.")
    parser.add_argument("--force", action="store_true", help="Overwrite a different frozen split.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["split"]
    keys, n_folds, seed = cfg["group_keys"], cfg["n_folds"], cfg["random_seed"]
    out_dir = args.out_dir or Path(cfg["out_dir"])

    plots_path = args.manifest_dir / "plots.parquet"
    if not plots_path.is_file():
        sys.exit(f"Missing {plots_path}. Run scripts/build_image_manifest.py first.")
    plots = pd.read_parquet(plots_path)
    plots = plots[plots["model_ready"]].rename(columns={keys["plot"]: "plot_id"})
    loc, geno = keys["location"], keys["genotype"]

    splits = {
        "lolo": lolo_folds(plots, loc, geno),
        "genotype_kfold": genotype_folds(plots, n_folds, seed, loc, geno),
        "random_kfold": random_folds(plots, n_folds, seed, loc, geno),
    }
    for scheme, folds in splits.items():
        validate_folds(folds, plots["plot_id"], scheme, None if scheme == "lolo" else n_folds)

    payloads = {f"{scheme}.csv": split_to_csv_bytes(f) for scheme, f in splits.items()}
    changed = [
        name
        for name, data in payloads.items()
        if (out_dir / name).is_file() and (out_dir / name).read_bytes() != data
    ]
    if changed and not args.force:
        sys.exit(
            f"Frozen split differs from the new one: {changed} in {out_dir}. Find out why "
            "(plots table or config changed?) before overwriting with --force."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (out_dir / name).write_bytes(data)
    manifest = {
        "source": str(plots_path.as_posix()),
        "n_plots": int(len(plots)),
        "plot_ids_sha256": plot_ids_digest(plots["plot_id"]),
        "n_folds": n_folds,
        "random_seed": seed,
        "group_keys": keys,
        "files": {
            f"{scheme}.csv": {
                "sha256": hashlib.sha256(payloads[f"{scheme}.csv"]).hexdigest(),
                "test_plots_per_location_and_fold": fold_counts(folds),
            }
            for scheme, folds in splits.items()
        },
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")

    lolo = splits["lolo"]
    print(f"{len(plots)} model-ready plots -> {out_dir}")
    for k, grp in lolo.groupby("fold"):
        print(f"  LOLO fold {k}: test {grp['location'].iloc[0]:<15} {len(grp):>4} plots")
    gk = splits["genotype_kfold"].groupby(["location", "fold"]).size().unstack()
    print("Genotype folds, test plots per location x fold:")
    print(gk.to_string())
    for name, info in manifest["files"].items():
        print(f"  {name:<20} sha256 {info['sha256']}")


if __name__ == "__main__":
    main()
