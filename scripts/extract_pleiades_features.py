"""Compute Pleiades six-band statistics, vegetation indices and mask fractions per plot image.

Milestone: M3
Needs the M2 manifest (run scripts/build_image_manifest.py first). Reads TIFs from the zip.

Outputs:
  --out-dir (default data/processed/features)
    pleiades_features.parquet   one row per plot x acquisition: IDs, date, DAP, mask QC,
                                band reflectance stats, index stats, paper_sum_* group
  --report-dir (default outputs/metrics)
    pleiades_features_summary.json   counts, reflectance-scale check, non-finite features
    pleiades_feature_medians.csv     median of key features per location x date (sanity check)

Usage:
  uv run python scripts/extract_pleiades_features.py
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

from agrifusion.features.extract import PAPER_SUM_PREFIX, pleiades_features
from agrifusion.imagery.readers import read_pleiades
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
]
QC_COLUMNS = [
    "n_pixels",
    "n_valid_pixels",
    "valid_pixel_fraction",
    "padding_fraction",
    "n_above_scale",
    "low_valid",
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
    fcfg = cfg["pleiades_features"]
    min_valid = cfg["masks"]["min_valid_pixel_fraction"]
    bands = dcfg["modalities"]["pleiades"]["bands"]
    nodata = dcfg["modalities"]["pleiades"].get("nodata", 0)
    scale = fcfg["reflectance_scale"]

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
    sat = manifest[manifest["modality"] == "pleiades"].reset_index(drop=True)
    print(f"Extracting features from {len(sat)} Pleiades images ...")

    rows = []
    with zipfile.ZipFile(archive) as z:
        for member in sat["archive_member"]:
            image = read_pleiades(z.read(member), bands, nodata)
            rows.append(
                pleiades_features(
                    image,
                    reflectance_scale=scale,
                    band_stats=fcfg["band_stats"],
                    indices=fcfg["indices"],
                    min_valid_fraction=min_valid,
                    soil_l=fcfg.get("savi_soil_l", 0.5),
                    paper_sum_layers=fcfg.get("paper_sum_layers", []),
                )
            )
    feats = pd.concat([sat[ID_COLUMNS], pd.DataFrame(rows)], axis=1)

    # ---- reflectance-scale check: SAVI is only valid if values are reflectance x scale ----------
    n_valid_values = int(feats["n_valid_pixels"].sum()) * len(bands)
    frac_above = float(feats["n_above_scale"].sum()) / max(n_valid_values, 1)
    scale_ok = frac_above <= fcfg["max_fraction_above_scale"]
    if not scale_ok:
        feats = feats.drop(
            columns=[c for c in feats.columns if c.startswith(("savi_", "paper_sum_savi"))]
        )

    feature_cols = [c for c in feats.columns if c not in ID_COLUMNS + QC_COLUMNS]
    usable = feats[~feats["low_valid"]]
    nonfinite = {c: int(n) for c, n in (~np.isfinite(usable[feature_cols])).sum().items() if n > 0}
    mid = [
        c
        for c in ["red_median", "nir_median", "ndvi_median", "ndre_median", "savi_median"]
        if c in feats.columns
    ]
    medians = (
        feats[feats["model_ready"]]
        .groupby(["location", "acquisition_date"])
        .agg(dap=("days_after_planting", "median"), **{c: (c, "median") for c in mid})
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
        "reflectance_check": {
            "scale": scale,
            "fraction_of_valid_values_above_scale": frac_above,
            "allowed": fcfg["max_fraction_above_scale"],
            "passed": scale_ok,
            "savi_kept": scale_ok,
            "band_reflectance_p99": {
                b: round(float(np.nanpercentile(feats[f"{b.lower()}_p90"], 99)), 4) for b in bands
            },
        },
        "nonfinite_features_in_usable_images": nonfinite,
        "config": {k: fcfg[k] for k in fcfg},
        "min_valid_pixel_fraction": min_valid,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out_dir / "pleiades_features.parquet", index=False)
    medians.to_csv(args.report_dir / "pleiades_feature_medians.csv", index=False)
    (args.report_dir / "pleiades_features_summary.json").write_text(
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
    rc = summary["reflectance_check"]
    print(
        f"Reflectance check: {frac_above:.2e} of values above scale "
        f"(allowed {rc['allowed']}) -> {'PASSED' if scale_ok else 'FAILED, SAVI dropped'}"
    )
    print("\nMedians per location x date (model-ready plots):")
    print(medians.to_string(index=False))


if __name__ == "__main__":
    main()
