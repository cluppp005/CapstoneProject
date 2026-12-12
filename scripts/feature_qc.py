"""Sanity-check the M3 feature tables: seasonal curves, UAV vs satellite, within-site correlations.

Milestone: M3
Needs uav_features.parquet and pleiades_features.parquet (run both extract_*_features.py first).
All checks are descriptive: nothing here selects features.

Outputs:
  --fig-dir (default outputs/figures/feature_qc)   charts and UAV green-mask examples (shareable:
                                                   numbers and UAV images only, no Airbus imagery)
  --report-dir (default outputs/metrics)
    feature_season_medians.csv     median features per site x date
    uav_vs_pleiades_agreement.csv  Pearson r of UAV vs satellite GLI at nearest dates
    feature_yield_spearman.csv     within-site Spearman r of key features with yield

Usage:
  uv run python scripts/feature_qc.py
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agrifusion.features.extract import green_mask
from agrifusion.features.qc import (
    nearest_date_pairs,
    pair_agreement,
    paired_values,
    plot_green_masks,
    plot_pair_scatter,
    plot_season_curves,
    season_medians,
    within_site_correlations,
)
from agrifusion.imagery.readers import read_uav
from agrifusion.settings import env_path

SAT_KEY = ["ndvi_median", "ndre_median", "savi_median", "gli_median", "nir_median"]
UAV_KEY = ["green_cover", "gli_median", "exg_median", "vari_median", "exg_gradient"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--archive", type=Path, help="Path to DataPublication_final.zip.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/processed/features"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/figures/feature_qc"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--max-gap-days", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    target = dcfg["target"]["column"]
    paths = {m: args.feature_dir / f"{m}_features.parquet" for m in ("uav", "pleiades")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        sys.exit(f"Missing {missing}. Run the extract_*_features.py scripts first.")
    uav = pd.read_parquet(paths["uav"])
    sat = pd.read_parquet(paths["pleiades"])
    plots = pd.read_parquet(args.manifest_dir / "plots.parquet")
    y = plots.set_index("plot_id")[target]
    locations = sorted(sat["location"].unique())

    import matplotlib.pyplot as plt

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Seasonal curves ------------------------------------------------------------------------
    sat_med = season_medians(sat, SAT_KEY)
    uav_med = season_medians(uav, UAV_KEY)
    pd.concat([sat_med.assign(modality="pleiades"), uav_med.assign(modality="uav")]).to_csv(
        args.report_dir / "feature_season_medians.csv", index=False
    )
    fig = plot_season_curves(
        [
            ("Satellite NDVI (median per site)", sat_med, "ndvi_median"),
            ("UAV green cover (median per site)", uav_med, "green_cover"),
            ("UAV GLI (median per site)", uav_med, "gli_median"),
        ],
        locations,
    )
    fig.savefig(args.fig_dir / "season_curves.png", dpi=150)
    plt.close(fig)

    # 2. UAV vs satellite on the same plots at the nearest dates --------------------------------
    pairs = nearest_date_pairs(uav, sat, args.max_gap_days)
    paired = paired_values(uav, sat, pairs, "gli_mean", "gli_mean")
    agreement = pair_agreement(paired)
    agreement.to_csv(args.report_dir / "uav_vs_pleiades_agreement.csv", index=False)
    fig = plot_pair_scatter(
        paired, agreement, locations, "Satellite GLI (plot mean)", "UAV GLI (plot mean)"
    )
    fig.savefig(args.fig_dir / "uav_vs_pleiades_gli.png", dpi=150)
    plt.close(fig)

    # 3. Within-site correlation with yield (descriptive; not used to choose features) ---------
    corr = pd.concat(
        [
            within_site_correlations(sat, SAT_KEY, y).assign(modality="pleiades"),
            within_site_correlations(uav, UAV_KEY, y).assign(modality="uav"),
        ]
    )
    corr.round(3).to_csv(args.report_dir / "feature_yield_spearman.csv", index=False)

    # 4. Green-mask examples: lowest- and highest-yield decile plot per site, middle UAV flight --
    archive = (
        args.archive
        or env_path("AGRIFUSION_ARCHIVE")
        or Path(dcfg["paths"]["raw_dir"]) / dcfg["dataset"]["archive_name"]
    )
    manifest = pd.read_parquet(args.manifest_dir / "image_manifest.parquet")
    examples = []
    if archive.is_file():
        ready = plots[plots["model_ready"]]
        with zipfile.ZipFile(archive) as z:
            for loc in locations:
                g = ready[ready["location"] == loc].sort_values(target).reset_index(drop=True)
                for q in (0.1, 0.9):
                    plot = g.iloc[int(q * (len(g) - 1))]
                    img = manifest[
                        (manifest["plot_id"] == plot["plot_id"])
                        & (manifest["modality"] == "uav")
                        & (manifest["timepoint"] == 2)
                    ].iloc[0]
                    im = read_uav(z.read(img["archive_member"]))
                    mask = green_mask(im)
                    rgb = np.moveaxis(im.data, 0, -1)
                    title = (
                        f"{loc} {plot[target]:.0f} bu/ac\n"
                        f"{img['acquisition_date'].date()} DAP {img['days_after_planting']}"
                    )
                    examples.append((title, rgb, mask, mask.sum() / im.valid.sum()))
        fig = plot_green_masks(examples)
        fig.savefig(args.fig_dir / "uav_green_mask_examples.png", dpi=130)
        plt.close(fig)

    pd.set_option("display.width", 200)
    print("UAV vs satellite GLI at nearest dates (Pearson r):")
    print(agreement.round(3).to_string(index=False))
    print("\nWithin-site Spearman r with yield, best date per site and feature:")
    long = corr.melt(
        id_vars=["location", "acquisition_date", "dap", "n_plots", "modality"],
        var_name="feature",
        value_name="r",
    ).dropna(subset=["r"])  # each modality has its own feature columns
    best = long.loc[
        long.groupby(["modality", "feature", "location"])["r"].apply(lambda s: s.abs().idxmax())
    ]
    print(
        best.pivot_table(index=["modality", "feature"], columns="location", values="r")
        .round(2)
        .to_string()
    )
    print(f"\nWrote {args.fig_dir} and {args.report_dir}")


if __name__ == "__main__":
    main()
