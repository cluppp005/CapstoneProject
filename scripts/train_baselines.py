"""Fit baseline models per modality set under the frozen leave-one-location-out split.

Milestone: M5
Needs ml_dataset.parquet + ml_dataset_features.json (build_ml_dataset.py) and data/splits/
(build_splits.py).

For every site set x cut-off x modality set x model in configs/evaluation.yaml, runs
leave-one-location-out (agrifusion.evaluation.cv.run_lolo): tuning, if any, uses only the training
locations of each fold. Every held-out plot gets exactly one prediction per run.

Outputs (--out-dir, default outputs/predictions):
  predictions.parquet   one row per run x test plot: run keys, plot_id, location, genotype, fold,
                        y_true, y_pred, chosen params, inner RMSE, seed, n_features
  run_info.json         inputs (with SHA-256), config snapshot, package versions

Then run scripts/evaluate.py to compute metrics from predictions.parquet.

Usage:
  uv run python scripts/train_baselines.py [--models ridge naive_mean]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import sklearn
import yaml

from agrifusion.evaluation.cv import grid_size, run_lolo
from agrifusion.evaluation.splits import exclude_locations, read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset-config", default="configs/ml_dataset.yaml")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/datasets"))
    parser.add_argument("--split-dir", type=Path, help="Defaults to split.out_dir in the config.")
    parser.add_argument("--out-dir", type=Path, help="Defaults to runs.out_dir in the config.")
    parser.add_argument("--models", nargs="+", help="Subset of the configured models.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel tuning jobs.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    split_dir = args.split_dir or Path(cfg["split"]["out_dir"])
    out_dir = args.out_dir or Path(cfg["runs"]["out_dir"])
    seed = cfg["split"]["random_seed"]

    data_path = args.dataset_dir / dcfg["out_name"]
    spec_path = args.dataset_dir / "ml_dataset_features.json"
    lolo_path, manifest_path = split_dir / "lolo.csv", split_dir / "split_manifest.json"
    missing = [str(p) for p in (data_path, spec_path, lolo_path, manifest_path) if not p.is_file()]
    if missing:
        sys.exit(f"Missing {missing}. Run build_splits.py and build_ml_dataset.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(lolo_path) != manifest["files"]["lolo.csv"]["sha256"]:
        sys.exit(f"{lolo_path} does not match its frozen SHA-256; rebuild or investigate.")

    df = pd.read_parquet(data_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    target, groups = spec["target"], spec["feature_groups"]
    lolo = read_split(lolo_path)
    prefix = {key: m["prefix"] for key, m in dcfg["modalities"].items()}

    models = cfg["models"]
    if args.models:
        unknown = set(args.models) - set(models)
        if unknown:
            sys.exit(f"Models not in the config: {sorted(unknown)}")
        models = {m: models[m] for m in args.models}

    site_sets = {}
    for name in cfg["runs"]["site_sets"]:
        drop = [] if name == "all" else cfg["sensitivity"][name]["exclude_locations"]
        site_sets[name] = exclude_locations(lolo, drop)

    runs, start = [], time.time()
    for site_set, folds in site_sets.items():
        for cut in spec["cutoffs"]:
            data = df[df["cutoff"] == cut["name"]]
            for modality_set in cfg["comparison"]["modality_sets"]:
                features = [
                    c
                    for m in modality_set
                    for c in groups[cfg["runs"]["feature_group"].format(prefix=prefix[m])]
                ]
                modality = "+".join(modality_set)
                for model, grid in models.items():
                    t0 = time.time()
                    preds, _ = run_lolo(
                        data, folds, features, target, model, grid or None, seed, args.n_jobs
                    )
                    preds.insert(0, "site_set", site_set)
                    preds.insert(1, "cutoff", cut["name"])
                    preds.insert(2, "modality", modality)
                    preds.insert(3, "model", model)
                    preds["seed"] = seed
                    preds["n_features"] = len(features)
                    runs.append(preds)
                    print(
                        f"{site_set:<15} {cut['name']:<6} {modality:<13} {model:<13} "
                        f"grid {grid_size(grid):>3}  {time.time() - t0:6.1f} s",
                        flush=True,
                    )

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.concat(runs, ignore_index=True)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)
    info = {
        "inputs": {
            str(p.as_posix()): sha256(p) for p in (data_path, spec_path, lolo_path, manifest_path)
        },
        "target": target,
        "target_unit": spec.get("target_unit"),
        "seed": seed,
        "models": models,
        "site_sets": {k: sorted(v["location"].unique()) for k, v in site_sets.items()},
        "modality_sets": cfg["comparison"]["modality_sets"],
        "feature_group": cfg["runs"]["feature_group"],
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "n_predictions": int(len(predictions)),
        "runtime_s": round(time.time() - start, 1),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"{len(predictions)} predictions -> {out_dir / 'predictions.parquet'}")


if __name__ == "__main__":
    main()
