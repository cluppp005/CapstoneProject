"""Join labelled plots with UAV/Pleiades image filenames and actual acquisition dates.

Milestone: M2
Reads the archive listing, ground truth and DateofCollection.xlsx directly from the zip, and the
header of every plot image (no pixels are decoded, nothing is extracted).

Outputs:
  --out-dir (default data/interim/manifests)
    image_manifest.parquet   one row per plot image: plot_id, modality, timepoint, date, DAP,
                             archive member, size, bands, dtype, CRS, bounds, label flags
    plots.parquet            one row per ground-truth plot with image-coverage flags
  --report-dir (default outputs/metrics)
    missing_image_report.csv   expected-but-missing images and images without a label row
    image_manifest_summary.json counts, header variants, band descriptions

Usage:
  uv run python scripts/build_image_manifest.py            # archive path from .env
  uv run python scripts/build_image_manifest.py --no-headers   # skip header reads (fast)
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.data.archive import list_archive
from agrifusion.data.ground_truth import load_collection_dates, load_ground_truth, read_member
from agrifusion.data.manifest import (
    attach_dates,
    image_table,
    missing_image_report,
    plots_table,
    read_image_header,
)
from agrifusion.settings import env_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--archive", type=Path, help="Path to DataPublication_final.zip.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--no-headers", action="store_true", help="Skip reading image headers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    norm = cfg.get("normalization", {})
    exp_aliases = norm.get("experiment_aliases", {})
    target = cfg["target"]["column"]

    archive = (
        args.archive
        or env_path("AGRIFUSION_ARCHIVE")
        or Path(cfg["paths"]["raw_dir"]) / cfg["dataset"]["archive_name"]
    )
    if not archive.is_file():
        sys.exit(f"Archive not found: {archive}. Set AGRIFUSION_ARCHIVE in .env or pass --archive.")

    with zipfile.ZipFile(archive) as z:
        gt = load_ground_truth(read_member(z, cfg["files"]["ground_truth_csv"]), exp_aliases)
        dates = load_collection_dates(
            read_member(z, cfg["files"]["date_of_collection_xlsx"]),
            norm.get("location_aliases", {}),
        )
        images = image_table(list_archive(archive), exp_aliases)
        manifest = attach_dates(images, dates, gt)

        if not args.no_headers:
            print(f"Reading {len(manifest)} image headers ...")
            headers = [
                read_image_header(z.read(member), ext)
                for member, ext in zip(
                    manifest["archive_member"], manifest["extension"], strict=True
                )
            ]
            manifest = pd.concat([manifest, pd.DataFrame(headers, index=manifest.index)], axis=1)

    plots = plots_table(gt, manifest, target)
    labelled = plots.set_index("plot_id")
    manifest["has_label_row"] = manifest["plot_id"].isin(labelled.index)
    manifest["has_yield"] = manifest["plot_id"].map(labelled["has_yield"]).fillna(False)
    manifest["model_ready"] = manifest["plot_id"].map(labelled["model_ready"]).fillna(False)
    report = missing_image_report(gt, manifest, dates, target)

    # Date rows with no images (expected: North Platte, which has no plot imagery).
    dates_present = dates[["location", "modality", "timepoint"]].drop_duplicates()
    unused_dates = dates_present.merge(
        manifest[["location", "modality", "timepoint"]].drop_duplicates(),
        how="left",
        indicator=True,
    ).query("_merge == 'left_only'")

    summary = {
        "archive": str(archive.resolve()),
        "n_images": len(manifest),
        "images_by_modality": manifest["modality"].value_counts().to_dict(),
        "n_plot_ids_with_images": int(manifest["plot_id"].nunique()),
        "n_label_rows_with_key": len(plots),
        "n_model_ready_plots": int(plots["model_ready"].sum()),
        "model_ready_by_location": plots.groupby("location")["model_ready"].sum().to_dict(),
        "issues": report.groupby(["issue", "detail"])
        .size()
        .rename("n")
        .reset_index()
        .to_dict("records"),
        "orphan_images_by_location": report.query("issue == 'image_without_label_row'")
        .groupby(["location", "modality"])
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index"),
        "date_rows_without_images": unused_dates[["location", "modality", "timepoint"]].to_dict(
            "records"
        ),
        "dap_range_by_modality": {
            m: [int(g.min()), int(g.max())]
            for m, g in manifest.dropna(subset=["days_after_planting"]).groupby("modality")[
                "days_after_planting"
            ]
        },
    }
    if not args.no_headers:
        summary["header_variants"] = {
            m: g.groupby(["color_mode", "band_count", "dtype", "crs"], dropna=False)
            .size()
            .rename("n")
            .reset_index()
            .astype({"band_count": int})
            .to_dict("records")
            for m, g in manifest.groupby("modality")
        }
        summary["band_descriptions"] = {
            m: g["band_descriptions"].value_counts().to_dict()
            for m, g in manifest.groupby("modality")
        }
        summary["size_px_by_modality"] = {
            m: {
                "width": [int(g["width"].min()), int(g["width"].max())],
                "height": [int(g["height"].min()), int(g["height"].max())],
            }
            for m, g in manifest.groupby("modality")
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(args.out_dir / "image_manifest.parquet", index=False)
    plots.to_parquet(args.out_dir / "plots.parquet", index=False)
    report.to_csv(args.report_dir / "missing_image_report.csv", index=False)
    (args.report_dir / "image_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    print(f"{len(manifest)} images, {summary['n_plot_ids_with_images']} plot IDs with images")
    print(
        f"{summary['n_model_ready_plots']} model-ready plots: {summary['model_ready_by_location']}"
    )
    print("Issues:")
    for rec in summary["issues"]:
        print(f"  {rec['issue']:<26} {rec['detail']:<30} {rec['n']}")
    print(f"Wrote {args.out_dir} and {args.report_dir}")


if __name__ == "__main__":
    main()
