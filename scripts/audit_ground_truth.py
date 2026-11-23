"""Audit ground truth: rows, plots, genotypes, locations, missing yield, duplicate keys.

Milestone: M1
Reads HYBRID_HIPS_V3.5_ALLPLOTS.csv and DateofCollection.xlsx directly from the zip
and cross-checks label keys against plot-image filenames (no images are extracted).

Outputs (in --out-dir):
  ground_truth_audit.json             overall counts, key checks, yield checks, issues
  ground_truth_summary_by_location.csv  per-location label and image coverage
  acquisition_dates.csv               location x modality x time point -> date and DAP

Usage:
  uv run python scripts/audit_ground_truth.py            # archive path from .env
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
from agrifusion.data.ground_truth import (
    PLOT_KEY,
    add_days_after_planting,
    load_collection_dates,
    load_ground_truth,
    normalize_experiment,
    read_member,
)
from agrifusion.settings import env_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--archive", type=Path, help="Path to DataPublication_final.zip.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metrics"))
    return parser.parse_args()


def image_keys(archive: Path, experiment_aliases: dict) -> pd.DataFrame:
    members = [m for m in list_archive(archive) if m.is_plot_image]
    df = pd.DataFrame(
        {
            "modality": [m.modality for m in members],
            "location": [m.location for m in members],
            "timepoint": [m.timepoint for m in members],
            "experiment_norm": [
                normalize_experiment(m.experiment, experiment_aliases) for m in members
            ],
            "range": [m.range for m in members],
            "row": [m.row for m in members],
        }
    )
    return df


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    norm = cfg.get("normalization", {})
    exp_aliases = norm.get("experiment_aliases", {})
    loc_aliases = norm.get("location_aliases", {})
    target = cfg["target"]["column"]
    lo, hi = cfg["target"]["plausible_range"]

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
            read_member(z, cfg["files"]["date_of_collection_xlsx"]), loc_aliases
        )
        sheets = pd.ExcelFile(z.open(_find(z, cfg["files"]["date_of_collection_xlsx"]))).sheet_names

    # ---- keys -------------------------------------------------------------------------------
    keyed = gt.dropna(subset=PLOT_KEY)
    dup_full_key = keyed[keyed.duplicated(PLOT_KEY, keep=False)]
    dup_without_experiment = keyed.duplicated(["location", "range", "row"], keep=False).sum()

    # ---- yield ------------------------------------------------------------------------------
    y = gt[target]
    has_genotype = gt["genotype"].notna()
    implausible = gt[y.notna() & ((y < lo) | (y > hi))]

    # ---- label <-> image coverage -----------------------------------------------------------
    imgs = image_keys(archive, exp_aliases)
    img_plot = imgs.drop_duplicates(["modality", *PLOT_KEY])
    n_tp = imgs.groupby("modality")["timepoint"].nunique().to_dict()
    tp_per_plot = imgs.groupby(["modality", *PLOT_KEY])["timepoint"].nunique().reset_index()
    full_tp = {
        mod: set(map(tuple, g[g["timepoint"] == n_tp[mod]][PLOT_KEY].values.tolist()))
        for mod, g in tp_per_plot.groupby("modality")
    }
    label_keys = set(map(tuple, keyed[PLOT_KEY].values.tolist()))
    labelled = gt[y.notna()]
    labelled_keys = set(map(tuple, labelled.dropna(subset=PLOT_KEY)[PLOT_KEY].values.tolist()))
    img_keys_any = {
        mod: set(map(tuple, g[PLOT_KEY].values.tolist())) for mod, g in img_plot.groupby("modality")
    }
    images_without_label = {mod: sorted(keys - label_keys) for mod, keys in img_keys_any.items()}
    labels_without_image = {mod: sorted(label_keys - keys) for mod, keys in img_keys_any.items()}
    paired_full = labelled_keys & full_tp.get("uav", set()) & full_tp.get("pleiades", set())

    # ---- per-location summary ---------------------------------------------------------------
    rows = []
    for loc, g in gt.groupby("location"):
        gk = set(map(tuple, g.dropna(subset=PLOT_KEY)[PLOT_KEY].values.tolist()))
        gl = set(map(tuple, g[g[target].notna()].dropna(subset=PLOT_KEY)[PLOT_KEY].values.tolist()))
        yy = g[target].dropna()
        rows.append(
            {
                "location": loc,
                "n_rows": len(g),
                "n_with_genotype": int(g["genotype"].notna().sum()),
                "n_with_yield": int(g[target].notna().sum()),
                "n_hybrids": int(g["genotype"].nunique()),
                "experiments": "|".join(sorted(g["experiment_norm"].dropna().unique())),
                "n_missing_experiment": int(g["experiment"].isna().sum()),
                "planting_dates": "|".join(
                    sorted(d.date().isoformat() for d in g["plantingDate"].dropna().unique())
                ),
                "yield_mean": round(yy.mean(), 2),
                "yield_std": round(yy.std(), 2),
                "yield_min": yy.min(),
                "yield_median": yy.median(),
                "yield_max": yy.max(),
                "n_uav_plot_images": int(
                    (img_plot.query("modality == 'uav'")["location"] == loc).sum()
                ),
                "n_pleiades_plot_images": int(
                    (img_plot.query("modality == 'pleiades'")["location"] == loc).sum()
                ),
                "n_labels_with_all_uav_tp": len(gk & full_tp.get("uav", set())),
                "n_labels_with_all_pleiades_tp": len(gk & full_tp.get("pleiades", set())),
                "n_yield_labels_paired_all_tp": len(gl & paired_full),
            }
        )
    summary = pd.DataFrame(rows)

    # ---- dates ------------------------------------------------------------------------------
    dates = add_days_after_planting(dates, gt)
    gt_locs, date_locs = set(gt["location"]), set(dates["location"])
    img_locs = set(imgs["location"])
    uav_sat_offset = (
        dates.pivot_table(
            index=["location", "timepoint"], columns="modality", values="acquisition_date"
        )
        .dropna()
        .assign(sat_minus_uav_days=lambda d: (d["pleiades"] - d["uav"]).dt.days)
        .reset_index()[["location", "timepoint", "sat_minus_uav_days"]]
    )

    def _k(t):  # tuple key -> readable string
        return "/".join(str(v) for v in t)

    report = {
        "archive": str(archive.resolve()),
        "ground_truth_file": cfg["files"]["ground_truth_csv"],
        "n_rows": len(gt),
        "columns": list(gt.columns.drop("experiment_norm")),
        "locations": sorted(gt_locs),
        "rows_by_location": gt["location"].value_counts().to_dict(),
        "plot_key": PLOT_KEY,
        "n_unique_plot_keys": int(keyed[PLOT_KEY].drop_duplicates().shape[0]),
        "n_duplicate_plot_key_rows": int(len(dup_full_key)),
        "n_rows_duplicated_on_location_range_row_only": int(dup_without_experiment),
        "index_column_unique": bool(gt["index"].is_unique),
        "n_missing_experiment": int(gt["experiment"].isna().sum()),
        "experiment_labels_source": gt["experiment"].value_counts(dropna=False).to_dict(),
        "experiment_aliases_applied": exp_aliases,
        "n_unique_hybrids": int(gt["genotype"].nunique()),
        "n_rows_without_genotype": int((~has_genotype).sum()),
        "rows_without_genotype_have_yield": int(gt.loc[~has_genotype, target].notna().sum()),
        "target": {
            "column": target,
            "unit": cfg["target"].get("source_unit"),
            "n_present": int(y.notna().sum()),
            "n_missing": int(y.isna().sum()),
            "n_missing_with_genotype": int((y.isna() & has_genotype).sum()),
            "min": float(y.min()),
            "max": float(y.max()),
            "mean": round(float(y.mean()), 2),
            "n_zero_or_negative": int((y <= 0).sum()),
            "plausible_range": [lo, hi],
            "n_outside_plausible_range": int(len(implausible)),
        },
        "missing_by_column": gt.isna().sum().drop("experiment_norm").to_dict(),
        "image_coverage": {
            "timepoints_per_modality": n_tp,
            "unique_image_plot_keys": {m: len(k) for m, k in img_keys_any.items()},
            "n_images_without_label_row": {m: len(v) for m, v in images_without_label.items()},
            "images_without_label_examples": {
                m: [_k(t) for t in v[:10]] for m, v in images_without_label.items()
            },
            "n_label_rows_without_image": {m: len(v) for m, v in labels_without_image.items()},
            "label_rows_without_image": {
                m: [_k(t) for t in v] for m, v in labels_without_image.items()
            },
            "n_yield_labels_with_all_uav_and_pleiades_tp": len(paired_full),
        },
        "locations_check": {
            "in_ground_truth": sorted(gt_locs),
            "in_collection_dates": sorted(date_locs),
            "in_image_folders": sorted(img_locs),
            "dates_only": sorted(date_locs - gt_locs),
            "ground_truth_without_dates": sorted(gt_locs - date_locs),
        },
        "collection_dates": {
            "sheets_in_workbook": sheets,
            "sheet_used": "Sheet1",
            "location_aliases_applied": loc_aliases,
            "n_rows": len(dates),
            "max_abs_sat_minus_uav_days": int(uav_sat_offset["sat_minus_uav_days"].abs().max()),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ground_truth_audit.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    summary.to_csv(args.out_dir / "ground_truth_summary_by_location.csv", index=False)
    dates_out = dates.merge(uav_sat_offset, on=["location", "timepoint"], how="left")
    dates_out.to_csv(args.out_dir / "acquisition_dates.csv", index=False, date_format="%Y-%m-%d")

    pd.set_option("display.width", 200)
    print(
        f"{report['n_rows']} rows, {report['n_unique_plot_keys']} unique plot keys, "
        f"{report['n_duplicate_plot_key_rows']} duplicate-key rows"
    )
    print(
        f"{report['n_unique_hybrids']} hybrids; "
        f"{report['n_rows_without_genotype']} rows without genotype"
    )
    t = report["target"]
    print(
        f"{target}: {t['n_present']} present, {t['n_missing']} missing, "
        f"range {t['min']}-{t['max']}, {t['n_outside_plausible_range']} outside {lo}-{hi}"
    )
    print(f"Yield labels with all UAV + Pleiades time points: {len(paired_full)}")
    print("Images without label row:", report["image_coverage"]["n_images_without_label_row"])
    print("Label rows without image:", report["image_coverage"]["n_label_rows_without_image"])
    print("Locations only in dates file:", report["locations_check"]["dates_only"])
    print(
        summary[
            [
                "location",
                "n_rows",
                "n_with_yield",
                "n_hybrids",
                "yield_mean",
                "n_yield_labels_paired_all_tp",
            ]
        ].to_string(index=False)
    )
    print(f"Wrote outputs to {args.out_dir}")


def _find(z: zipfile.ZipFile, name: str) -> str:
    return next(n for n in z.namelist() if n.rsplit("/", 1)[-1] == name)


if __name__ == "__main__":
    main()
