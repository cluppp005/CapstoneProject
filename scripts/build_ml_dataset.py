"""Build one row per plot x cut-off from the image features available by the cut-off.

Milestone: M4
Needs plots.parquet (build_image_manifest.py), uav_features.parquet and pleiades_features.parquet
(extract_*_features.py). Run build_splits.py as well: this script checks that the dataset covers
exactly the plots of the frozen split.

Outputs:
  --out-dir (default data/processed/datasets)
    ml_dataset.parquet           one row per model-ready plot x cut-off; target in its own column
    ml_dataset_features.json     feature groups, target, id/context columns, cut-offs, exclusions
  --report-dir (default outputs/metrics)
    ml_dataset_sources.csv       per cut-off x location x modality: images used, dates, DAP
    ml_dataset_summary.json      row counts and column counts per group

Usage:
  uv run python scripts/build_ml_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.data.ml_dataset import (
    build_ml_dataset,
    check_feature_names,
    feature_columns,
    feature_groups,
    parse_cutoffs,
    validate_ml_dataset,
)
from agrifusion.evaluation.splits import plot_ids_digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/ml_dataset.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset-config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/processed/features"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/datasets"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/metrics"))
    return parser.parse_args()


def source_report(df: pd.DataFrame, prefixes: list[str]) -> pd.DataFrame:
    rows = []
    for p in prefixes:
        g = df.groupby(["cutoff", "location"])
        rep = g.agg(
            n_plots=("plot_id", "size"),
            n_images_min=(f"{p}_n_images", "min"),
            n_images_max=(f"{p}_n_images", "max"),
            source_date_min=(f"{p}_source_date", "min"),
            source_date_max=(f"{p}_source_date", "max"),
            source_dap_min=(f"{p}_source_dap", "min"),
            source_dap_max=(f"{p}_source_dap", "max"),
        ).reset_index()
        rep.insert(2, "modality", p)
        rows.append(rep)
    return pd.concat(rows).sort_values(["cutoff", "location", "modality"])


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    target = dcfg["target"]["column"]
    cutoffs = parse_cutoffs(cfg["cutoffs"])

    plots_path = args.manifest_dir / "plots.parquet"
    paths = {m["prefix"]: args.feature_dir / m["file"] for m in cfg["modalities"].values()}
    missing = [str(p) for p in [plots_path, *paths.values()] if not p.is_file()]
    if missing:
        sys.exit(f"Missing {missing}. Run the M2 and M3 scripts first.")
    plots = pd.read_parquet(plots_path)
    plots = plots[plots["model_ready"]]

    tables, feats_by_prefix, excluded = {}, {}, {}
    for prefix, path in paths.items():
        table = pd.read_parquet(path)
        feats = feature_columns(
            table, cfg["image_metadata_columns"], cfg["exclude_feature_patterns"]
        )
        tables[prefix] = (table, feats)
        feats_by_prefix[prefix] = feats
        meta = set(cfg["image_metadata_columns"])
        excluded[prefix] = [c for c in table.columns if c not in feats and c not in meta]

    groups = feature_groups(feats_by_prefix)
    check_feature_names(
        [c for cols in groups.values() for c in cols], cfg["forbidden_feature_substrings"]
    )
    df = build_ml_dataset(
        plots,
        tables,
        cutoffs,
        target,
        context_columns=cfg["plot_context_columns"],
        uav_unreliable_locations=cfg["uav_unreliable_locations"],
    )
    validate_ml_dataset(df, list(paths), groups, target)

    split_manifest = args.split_dir / "split_manifest.json"
    if split_manifest.is_file():
        frozen = json.loads(split_manifest.read_text(encoding="utf-8"))["plot_ids_sha256"]
        if frozen != plot_ids_digest(df["plot_id"].unique()):
            sys.exit("Dataset plots differ from the frozen split's plots. Rebuild or investigate.")
    else:
        print(f"Warning: {split_manifest} not found; run scripts/build_splits.py.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / cfg["out_name"]
    df.to_parquet(out_path, index=False)

    group_cols = {c for cols in groups.values() for c in cols}
    spec = {
        "dataset": out_path.as_posix(),
        "row_key": ["plot_id", "cutoff"],
        "target": target,
        "target_unit": dcfg["target"].get("source_unit"),
        "cutoffs": [
            {"name": c.name, "date": str(c.date.date()), "primary": c.primary} for c in cutoffs
        ],
        "primary_feature_groups": [f"{p}_latest" for p in paths],
        "feature_groups": groups,
        "non_feature_columns": [c for c in df.columns if c not in group_cols and c != target],
        "excluded_source_columns": excluded,
        "uav_unreliable_locations": cfg["uav_unreliable_locations"],
    }
    (args.out_dir / "ml_dataset_features.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )

    sources = source_report(df, list(paths))
    sources.to_csv(args.report_dir / "ml_dataset_sources.csv", index=False)
    summary = {
        "n_rows": int(len(df)),
        "n_plots": int(df["plot_id"].nunique()),
        "rows_per_cutoff": df["cutoff"].value_counts().sort_index().to_dict(),
        "plots_per_location": df.drop_duplicates("plot_id")["location"]
        .value_counts()
        .sort_index()
        .to_dict(),
        "n_columns_per_group": {k: len(v) for k, v in groups.items()},
        "summary_change_missing_rows": {p: int(df[f"{p}_n_images"].lt(2).sum()) for p in paths},
    }
    (args.report_dir / "ml_dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"{len(df)} rows ({summary['n_plots']} plots x {len(cutoffs)} cut-offs) -> {out_path}")
    print("Columns per feature group:", summary["n_columns_per_group"])
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(sources.to_string(index=False))


if __name__ == "__main__":
    main()
