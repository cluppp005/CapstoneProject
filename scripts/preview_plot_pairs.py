"""Render labelled UAV/Pleiades sample pairs and mask diagnostics for visual QC.

Milestone: M2-M3
Needs the M2 manifest (run scripts/build_image_manifest.py first). Reads images from the zip.

Outputs (in --out-dir, default outputs/figures/image_qc_report; gitignored):
  <location>/<plot_id>.png    UAV RGB, Pleiades true colour and false colour, in date order
  qc_images.csv               one row per rendered image: date, DAP, valid fraction, band means
  pleiades_band_check.csv     median band means per location x date (band-order sanity check)

Figures contain Airbus-derived imagery: keep them local, never commit or share them.

Usage:
  uv run python scripts/preview_plot_pairs.py                     # 5 plots per location
  uv run python scripts/preview_plot_pairs.py --plot-id Ames-4231-10-2
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from agrifusion.imagery.preview import band_means, plot_figure, select_qc_plots
from agrifusion.imagery.readers import read_pleiades, read_uav, uav_alpha_disagreement
from agrifusion.settings import env_path

TRUE_COLOR = ["Red", "Green", "Blue"]
FALSE_COLOR = ["NIR", "Red", "Green"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/image_processing.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--archive", type=Path, help="Path to DataPublication_final.zip.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures/image_qc_report"))
    parser.add_argument("--per-location", type=int, help="Override qc.examples_per_location.")
    parser.add_argument("--plot-id", action="append", help="Render these plots (repeatable).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    pl_cfg = dcfg["modalities"]["pleiades"]
    bands, nodata = pl_cfg["bands"], pl_cfg.get("nodata", 0)
    target = dcfg["target"]["column"]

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
    plots = pd.read_parquet(args.manifest_dir / "plots.parquet")
    if args.plot_id:
        unknown = set(args.plot_id) - set(plots["plot_id"])
        if unknown:
            sys.exit(f"Unknown plot IDs: {sorted(unknown)}")
        sample = plots[plots["plot_id"].isin(args.plot_id)]
    else:
        n = args.per_location or cfg["qc"]["examples_per_location"]
        sample = select_qc_plots(plots, n, target)

    import matplotlib.pyplot as plt

    records = []
    with zipfile.ZipFile(archive) as z:
        for plot in sample.itertuples(index=False):
            imgs = manifest[manifest["plot_id"] == plot.plot_id].sort_values("acquisition_date")
            panels = {"uav": [], "pleiades": []}
            for img in imgs.itertuples(index=False):
                raw = z.read(img.archive_member)
                if img.modality == "uav":
                    im = read_uav(raw)
                    extra = {"alpha_disagreement": uav_alpha_disagreement(raw)}
                else:
                    im = read_pleiades(raw, bands, nodata)
                    extra = band_means(im)
                date = img.acquisition_date.date().isoformat()
                name = f"TP{img.timepoint} {date}\nDAP {img.days_after_planting}"
                panels[img.modality].append((name, im))
                records.append(
                    {
                        "plot_id": plot.plot_id,
                        "location": plot.location,
                        target: getattr(plot, target),
                        "modality": img.modality,
                        "timepoint": img.timepoint,
                        "acquisition_date": date,
                        "days_after_planting": img.days_after_planting,
                        "height": im.valid.shape[0],
                        "width": im.valid.shape[1],
                        "valid_fraction": round(im.valid_fraction, 4),
                        **extra,
                    }
                )
            title = (
                f"{plot.plot_id}   genotype {plot.genotype}   "
                f"{target} {getattr(plot, target):.1f} bu/acre"
            )
            fig = plot_figure(title, panels["uav"], panels["pleiades"], TRUE_COLOR, FALSE_COLOR)
            out = args.out_dir / plot.location / f"{plot.plot_id}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=110)
            plt.close(fig)
            print(f"  {out}")

    qc = pd.DataFrame(records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    qc.to_csv(args.out_dir / "qc_images.csv", index=False)

    sat = qc[qc["modality"] == "pleiades"]
    check = (
        sat.groupby(["location", "acquisition_date"])
        .agg(
            dap_min=("days_after_planting", "min"),
            dap_max=("days_after_planting", "max"),
            **{b: (b, "median") for b in bands},
        )
        .round(0)
        .reset_index()
    )
    check["nir_over_red"] = (check["NIR"] / check["Red"]).round(2)
    check.to_csv(args.out_dir / "pleiades_band_check.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nRendered {sample['plot_id'].nunique()} plots, {len(qc)} images -> {args.out_dir}")
    print("\nValid-pixel fraction by modality (min / median):")
    print(qc.groupby("modality")["valid_fraction"].agg(["min", "median"]).round(3).to_string())
    uav = qc[qc["modality"] == "uav"]["alpha_disagreement"].dropna()
    if len(uav):
        print(
            f"UAV alpha vs zero-RGB disagreement: max {uav.max():.4f} over {len(uav)} RGBA images"
        )
    print("\nPleiades median band means (NIR/Red should be > 1 over canopy):")
    print(check.to_string(index=False))


if __name__ == "__main__":
    main()
