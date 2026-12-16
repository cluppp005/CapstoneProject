"""Build the self-contained offline demo bundle: images, features, models and result tables.

Milestone: M6
Needs the Dryad zip, the M2 manifest, the M4 dataset and the M5 outputs (train_baselines.py,
evaluate.py, run_hybrid_baseline.py, error_analysis.py). The app itself then needs only the bundle.

The build stops unless the bundled models reproduce the saved M5 predictions for every plot.

Output: data/processed/demo/ (see agrifusion.app.bundle). It holds renderings of Airbus images:
never commit or publish it.

Usage:
  uv run python scripts/build_demo_bundle.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from agrifusion.app.bundle import DemoBundle, render_satellite, render_uav, write_manifest
from agrifusion.evaluation.metrics import metrics_table
from agrifusion.imagery.preview import select_qc_plots
from agrifusion.imagery.readers import read_pleiades, read_uav
from agrifusion.settings import env_path

RESULTS = ("site_mean_r_bootstrap", "paired_differences", "error_decomposition")
PLOT_COLUMNS = [
    "plot_id", "location", "experiment_norm", "range", "row", "genotype", "plantingDate",
    "nitrogenTreatment", "poundsOfNitrogenPerAcre",
]  # fmt: skip
SOURCE_COLUMNS = [
    "plot_id", "cutoff_date", "uav_reliable", "uav_source_date", "uav_source_dap",
    "sat_source_date", "sat_source_dap",
]  # fmt: skip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to YAML config.")
    parser.add_argument("--eval-config", default="configs/evaluation.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset_maize_dryad.yaml")
    parser.add_argument("--archive", type=Path, help="Path to DataPublication_final.zip.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/interim/manifests"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/datasets"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--out-dir", type=Path, help="Defaults to out_dir in the config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ecfg = yaml.safe_load(Path(args.eval_config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    target, sat_cfg = dcfg["target"]["column"], dcfg["modalities"]["pleiades"]
    out = args.out_dir or Path(cfg["out_dir"])
    model_dir, pred_dir = Path(ecfg["demo_model"]["out_dir"]), Path(ecfg["runs"]["out_dir"])
    archive = (
        args.archive
        or env_path("AGRIFUSION_ARCHIVE")
        or Path(dcfg["paths"]["raw_dir"]) / dcfg["dataset"]["archive_name"]
    )
    needed = [
        archive,
        args.manifest_dir / "image_manifest.parquet",
        args.manifest_dir / "plots.parquet",
        args.dataset_dir / "ml_dataset.parquet",
        model_dir / "model_info.json",
        pred_dir / "predictions.parquet",
        pred_dir / "hybrid_predictions.parquet",
        *(args.metrics_dir / f"{name}.csv" for name in RESULTS),
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        sys.exit(f"Missing {missing}. Run the M2-M5 scripts first (see README).")

    info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(args.dataset_dir / "ml_dataset.parquet")
    data = data[data["cutoff"] == info["cutoff"]]
    plots = pd.read_parquet(args.manifest_dir / "plots.parquet")
    images = pd.read_parquet(args.manifest_dir / "image_manifest.parquet")
    sample = select_qc_plots(plots, cfg["plots_per_location"], target)[PLOT_COLUMNS]
    sample = sample.merge(data[SOURCE_COLUMNS], on="plot_id", validate="one_to_one")
    unknown = set(dcfg["solar_panel_plots"]) - set(data["plot_id"])
    if unknown:
        sys.exit(f"solar_panel_plots not in the dataset: {sorted(unknown)}")
    sample["solar_panel"] = sample["plot_id"].isin(dcfg["solar_panel_plots"])

    # Start clean, but only ever clear a folder this script made.
    if out.exists() and any(p.name != ".gitkeep" for p in out.iterdir()):
        if not (out / "bundle.json").is_file():
            sys.exit(f"{out} is not empty and is not a demo bundle; choose another --out-dir.")
        shutil.rmtree(out)
    for sub in ("models", "results", "images"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    sample.to_parquet(out / "plots.parquet", index=False)
    data[["plot_id", "location", *info["features"]]].to_parquet(
        out / "features.parquet", index=False
    )
    data[["plot_id", "location", target]].rename(columns={target: "yield_measured"}).to_parquet(
        out / "ground_truth.parquet", index=False
    )
    for name in ["model_info.json", *(f["file"] for f in info["folds"].values())]:
        shutil.copy2(model_dir / name, out / "models" / name)

    preds = pd.concat(
        [pd.read_parquet(pred_dir / f"{n}.parquet") for n in ("predictions", "hybrid_predictions")]
    )
    preds = preds[(preds["cutoff"] == info["cutoff"]) & (preds["variant"] == "latest")]
    metrics_table(preds, by=["site_set", "modality", "model"]).to_csv(
        out / "results" / "metrics.csv", index=False
    )
    for name in RESULTS:
        shutil.copy2(args.metrics_dir / f"{name}.csv", out / "results" / f"{name}.csv")

    # Images the model actually used: the latest on or before the cut-off.
    members = images.set_index(["plot_id", "modality", "acquisition_date"])["archive_member"]
    with zipfile.ZipFile(archive) as z:
        for location, grp in sample.groupby("location"):
            sats = []
            for p in grp.itertuples():
                folder = out / "images" / p.plot_id
                folder.mkdir()
                uav = read_uav(z.read(members.loc[(p.plot_id, "uav", p.uav_source_date)]))
                Image.fromarray(render_uav(uav)).save(folder / "uav.png", optimize=True)
                raw = z.read(members.loc[(p.plot_id, "pleiades", p.sat_source_date)])
                sats.append(read_pleiades(raw, sat_cfg["bands"], sat_cfg.get("nodata", 0)))
            for view, v in cfg["satellite_views"].items():
                shown = render_satellite(sats, v["bands"], v["linked"], cfg["image_height"])
                for plot_id, rgb in zip(grp["plot_id"], shown, strict=True):
                    path = out / "images" / plot_id / f"satellite_{view}.png"
                    Image.fromarray(rgb).save(path, optimize=True)
            print(f"  {location}: {len(grp)} plots", flush=True)

    write_manifest(
        out,
        {
            "cutoff": info["cutoff"],
            "cutoff_date": str(data["cutoff_date"].iloc[0].date()),
            "selection": f"{cfg['plots_per_location']} plots per site at evenly spaced yield "
            "quantiles (5% to 95%)",
            "model_inputs": info["inputs"],
        },
    )

    # The bundle must give exactly the predictions that the M5 metrics were computed from.
    bundle = DemoBundle(out)
    saved = preds[
        (preds["site_set"] == info["site_set"])
        & (preds["modality"] == info["modality"])
        & (preds["model"] == info["model"])
    ].set_index("plot_id")["y_pred"]
    live = pd.concat([bundle.predict_site(loc) for loc in bundle.locations])
    if len(live) != len(saved) or not np.allclose(live, saved.loc[live.index]):
        sys.exit("Bundled models do not reproduce the saved M5 predictions.")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"{len(sample)} plots, {len(live)} predictions reproduced, {size:.0f} MB -> {out}")
    print(bundle.manifest["notice"])


if __name__ == "__main__":
    main()
