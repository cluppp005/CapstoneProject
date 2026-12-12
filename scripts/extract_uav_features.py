"""Compute per-plot UAV RGB statistics, colour indices, green cover, texture and mask fractions.

Milestone: M3
Needs the M2 manifest (run scripts/build_image_manifest.py first). Reads PNGs from the zip.

Outputs:
  --out-dir (default data/processed/features)
    uav_features.parquet   one row per plot x flight: IDs, date, DAP, mask QC, RGB stats,
                           index stats, green_cover, exg_gradient, paper_sum_* group
  --report-dir (default outputs/metrics)
    uav_features_summary.json   counts, non-finite features, saturation
    uav_feature_medians.csv     median of key features per location x date (sanity check)

Usage:
  uv run python scripts/extract_uav_features.py
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agrifusion.features.extract import PAPER_SUM_PREFIX, uav_features
from agrifusion.imagery.readers import read_uav
from agrifusion.settings import env_path

ID_COLUMNS = [
    "plot_id",
    "location",
    "experiment_norm",
    "range",
    "row",
    "timepoint",
    "acquisition_date",
    "days_after_planting",
    "has_yield",
    "model_ready",
    "color_mode",
]
QC_COLUMNS = [
    "n_pixels",
    "n_valid_pixels",
    "valid_pixel_fraction",
    "padding_fraction",
    "low_valid",
    "saturated_fraction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/image_processing.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--archive", type=Path, help="Path to DataPublication_final.zip.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/features"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/metrics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    fcfg = cfg["uav_features"]
    min_valid = cfg["masks"]["min_valid_pixel_fraction"]

    archive = (
        args.archive
        or env_path("AGRIFUSION_ARCHIVE")
        or Path(dcfg["paths"]["raw_dir"]) / dcfg["dataset"]["archive_name"]
    )
    if not archive.is_file():
        sys.exit(f"Archive not found: {archive}. Set AGRIFUSION_ARCHIVE in .env or pass --archive.")
    manifest_path = args.manifest_dir / "image_manifest.parquet"
    if not manifest_path.is_file():
        sys.exit(f"{manifest_path} not found. Run scripts/build_image_manifest.py first.")

    manifest = pd.read_parquet(manifest_path)
    uav = manifest[manifest["modality"] == "uav"].reset_index(drop=True)
    print(f"Extracting features from {len(uav)} UAV images ...")

    rows = []
    with zipfile.ZipFile(archive) as z:
        for i, member in enumerate(uav["archive_member"], 1):
            rows.append(
                uav_features(
                    read_uav(z.read(member)),
                    rgb_stats=fcfg["rgb_stats"],
                    indices=fcfg["indices"],
                    min_valid_fraction=min_valid,
                    paper_sum_layers=fcfg.get("paper_sum_layers", []),
                )
            )
            if i % 1000 == 0:
                print(f"  {i}/{len(uav)}")
    feats = pd.concat([uav[ID_COLUMNS], pd.DataFrame(rows)], axis=1)

    feature_cols = [c for c in feats.columns if c not in ID_COLUMNS + QC_COLUMNS]
    usable = feats[~feats["low_valid"]]
    nonfinite = {c: int(n) for c, n in (~np.isfinite(usable[feature_cols])).sum().items() if n > 0}
    key = ["green_cover", "gli_median", "exg_median", "vari_median", "exg_gradient"]
    medians = (
        feats[feats["model_ready"]]
        .groupby(["location", "acquisition_date"])
        .agg(dap=("days_after_planting", "median"), **{c: (c, "median") for c in key})
        .round(3)
        .reset_index()
    )

    summary = {
        "archive": str(archive.resolve()),
        "n_images": len(feats),
        "n_model_ready_images": int(feats["model_ready"].sum()),
        "n_features": len(feature_cols),
        "n_main_features": len([c for c in feature_cols if not c.startswith(PAPER_SUM_PREFIX)]),
        "n_paper_sum_features": len([c for c in feature_cols if c.startswith(PAPER_SUM_PREFIX)]),
        "n_low_valid_images": int(feats["low_valid"].sum()),
        "valid_pixel_fraction": {
            "min": round(float(feats["valid_pixel_fraction"].min()), 4),
            "median": round(float(feats["valid_pixel_fraction"].median()), 4),
            "max": round(float(feats["valid_pixel_fraction"].max()), 4),
        },
        "saturated_fraction_max": round(float(feats["saturated_fraction"].max()), 4),
        "images_with_saturation_over_1pct": int((feats["saturated_fraction"] > 0.01).sum()),
        "nonfinite_features_in_usable_images": nonfinite,
        "config": fcfg,
        "min_valid_pixel_fraction": min_valid,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out_dir / "uav_features.parquet", index=False)
    medians.to_csv(args.report_dir / "uav_feature_medians.csv", index=False)
    (args.report_dir / "uav_features_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    pd.set_option("display.width", 200)
    print(
        f"{len(feats)} rows, {len(feature_cols)} features "
        f"({summary['n_paper_sum_features']} in the paper_sum_ group)"
    )
    print(
        f"Low-valid images: {summary['n_low_valid_images']}; "
        f"non-finite features in usable images: {nonfinite or 'none'}"
    )
    print(
        f"Saturation: max {summary['saturated_fraction_max']:.4f}; "
        f"{summary['images_with_saturation_over_1pct']} images above 1%"
    )
    print("\nMedians per location x date (model-ready plots):")
    print(medians.to_string(index=False))


if __name__ == "__main__":
    main()
