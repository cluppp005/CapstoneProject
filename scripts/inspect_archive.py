"""Count file formats, bytes and location/modality/time-point directories in the archive.

Milestone: M1
Reads the zip listing only; no images are extracted.

Outputs (in --out-dir):
  archive_inventory.csv          one row per archive member, with parsed plot-image fields
  archive_coverage_summary.csv   files and bytes per modality x location x time point
  archive_inspection.json        checksum check, totals, key files, parse issues

Usage:
  uv run python scripts/inspect_archive.py            # archive path from .env
  uv run python scripts/inspect_archive.py --archive C:/path/to/DataPublication_final.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.data.archive import list_archive, members_to_records, sha256_of
from agrifusion.settings import env_path

KEY_FILES = ("ground_truth_csv", "date_of_collection_xlsx", "documentation_notebook")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument(
        "--archive",
        type=Path,
        help="Path to DataPublication_final.zip (default: AGRIFUSION_ARCHIVE from .env, "
        "then <raw_dir>/<archive_name> from config).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument(
        "--skip-checksum", action="store_true", help="Skip SHA-256 verification (~1 min)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds = cfg["dataset"]
    archive = (
        args.archive
        or env_path("AGRIFUSION_ARCHIVE")
        or Path(cfg["paths"]["raw_dir"]) / ds["archive_name"]
    )
    if not archive.is_file():
        sys.exit(f"Archive not found: {archive}. Set AGRIFUSION_ARCHIVE in .env or pass --archive.")

    report: dict = {
        "archive": str(archive.resolve()),
        "inspected_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "size_bytes": archive.stat().st_size,
        "expected_size_bytes": ds.get("archive_size_bytes"),
    }
    report["size_matches"] = report["size_bytes"] == report["expected_size_bytes"]

    if args.skip_checksum:
        report["sha256"] = None
        report["sha256_matches"] = None
    else:
        print("Computing SHA-256 ...")
        report["sha256"] = sha256_of(archive)
        expected = (ds.get("archive_sha256") or "").lower()
        report["sha256_matches"] = report["sha256"] == expected if expected else None

    df = pd.DataFrame(members_to_records(list_archive(archive)))
    df = df.astype({"timepoint": "Int64", "range": "Int64", "row": "Int64"})
    files = df[~df["is_dir"]]
    images = files[files["is_plot_image"]]

    coverage = (
        images.groupby(["modality", "location", "timepoint"], dropna=False)
        .agg(
            n_files=("path", "size"),
            total_bytes=("size_bytes", "sum"),
            n_experiments=("experiment", "nunique"),
            experiments=("experiment", lambda s: "|".join(sorted(set(s)))),
        )
        .reset_index()
    )

    names = files["path"].str.rsplit("/", n=1).str[-1]
    key_files = {}
    for key in KEY_FILES:
        fname = cfg["files"][key]
        hits = files.loc[names == fname, "path"].tolist()
        key_files[key] = hits

    issues = files[files["parse_issue"].notna()]
    report.update(
        {
            "n_members": int(len(df)),
            "n_files": int(len(files)),
            "total_uncompressed_bytes": int(files["size_bytes"].sum()),
            "files_by_extension": files["extension"].value_counts().to_dict(),
            "files_by_top_dir": files["top_dir"].value_counts(dropna=False).to_dict(),
            "n_plot_images": int(len(images)),
            "plot_images_by_modality": images["modality"].value_counts().to_dict(),
            "locations_by_modality": {
                mod: sorted(g["location"].unique()) for mod, g in images.groupby("modality")
            },
            "timepoints_by_modality": {
                mod: sorted(int(t) for t in g["timepoint"].unique())
                for mod, g in images.groupby("modality")
            },
            "experiment_labels": sorted(images["experiment"].unique()),
            "key_files": key_files,
            "n_parse_issues": int(len(issues)),
            "parse_issue_examples": issues[["path", "parse_issue"]].head(20).to_dict("records"),
        }
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "archive_inventory.csv", index=False)
    coverage.to_csv(args.out_dir / "archive_coverage_summary.csv", index=False)
    (args.out_dir / "archive_inspection.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    print(f"Size matches config: {report['size_matches']}")
    print(f"SHA-256 matches config: {report['sha256_matches']}")
    print(f"{report['n_files']} files, {report['n_plot_images']} plot images")
    print(coverage[["modality", "location", "timepoint", "n_files"]].to_string(index=False))
    print(f"Parse issues: {report['n_parse_issues']}")
    for key, hits in key_files.items():
        print(f"{key}: {hits or 'NOT FOUND'}")
    print(f"Wrote outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
