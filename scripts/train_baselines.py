"""Fit baseline models per modality set under the frozen leave-one-location-out split.

Milestone: M5
Needs ml_dataset.parquet + ml_dataset_features.json (build_ml_dataset.py) and data/splits/
(build_splits.py).

Steps (all settings in configs/evaluation.yaml):
1. Core runs: every site set x cut-off x modality set x model, latest-image features
   (variant "latest"). Tuning, if any, uses only the training locations of each fold.
2. Selection: the model with the lowest mean inner (tuning) RMSE on `selection.select_on`.
   Test scores are never used.
3. Ablations: the selected model with extra columns (variant = ablation name), primary cut-off,
   site set "all", every modality set.
4. Demo model: the selected model on `select_on` is refitted (deterministic), checked against its
   saved predictions, and its fitted model per outer fold is saved.

Outputs:
  outputs/predictions/predictions.parquet  one row per run x test plot: run keys (site_set,
                                           cutoff, modality, model, variant), plot_id, location,
                                           genotype, fold, y_true, y_pred, params, inner_rmse,
                                           seed, n_features
  outputs/predictions/run_info.json        inputs (SHA-256), selection scores, config, versions
  outputs/models/demo/fold_<k>_<location>.joblib, model_info.json

Then run scripts/evaluate.py to compute metrics from predictions.parquet.

Usage:
  uv run python scripts/train_baselines.py                 # ~15 min with 16 cores
  uv run python scripts/train_baselines.py --models ridge naive_mean --core-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from agrifusion.evaluation.cv import grid_size, run_lolo, select_by_inner_score
from agrifusion.evaluation.splits import exclude_locations, read_split

RUN_KEYS = ["site_set", "cutoff", "modality", "model", "variant"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    parser.add_argument("--dataset-config", default="configs/ml_dataset.yaml")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed/datasets"))
    parser.add_argument("--split-dir", type=Path, help="Defaults to split.out_dir in the config.")
    parser.add_argument("--out-dir", type=Path, help="Defaults to runs.out_dir in the config.")
    parser.add_argument("--models", nargs="+", help="Subset of the configured models.")
    parser.add_argument("--core-only", action="store_true", help="Skip ablations and demo model.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel tuning jobs.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_list(groups, prefix, modality_set, patterns, context=()) -> list[str]:
    cols = [c for m in modality_set for p in patterns for c in groups[p.format(prefix=prefix[m])]]
    return cols + list(context)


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
    inputs = (data_path, spec_path, lolo_path, manifest_path)
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        sys.exit(f"Missing {missing}. Run build_splits.py and build_ml_dataset.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(lolo_path) != manifest["files"]["lolo.csv"]["sha256"]:
        sys.exit(f"{lolo_path} does not match its frozen SHA-256; rebuild or investigate.")

    df = pd.read_parquet(data_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    target, groups = spec["target"], spec["feature_groups"]
    primary = next(c["name"] for c in spec["cutoffs"] if c["primary"])
    lolo = read_split(lolo_path)
    prefix = {key: m["prefix"] for key, m in dcfg["modalities"].items()}
    latest = [cfg["runs"]["feature_group"]]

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

    def run(site_set, cutoff, modality_set, model, features, variant):
        t0 = time.time()
        data = df[df["cutoff"] == cutoff]
        grid = models[model] or None
        preds, fitted = run_lolo(
            data, site_sets[site_set], features, target, model, grid, seed, args.n_jobs
        )
        keys = dict(
            zip(RUN_KEYS, (site_set, cutoff, "+".join(modality_set), model, variant), strict=True)
        )
        for i, (k, v) in enumerate(keys.items()):
            preds.insert(i, k, v)
        preds["seed"] = seed
        preds["n_features"] = len(features)
        print(
            f"{site_set:<15} {cutoff:<6} {keys['modality']:<13} {model:<13} {variant:<9} "
            f"grid {grid_size(grid):>3}  {time.time() - t0:6.1f} s",
            flush=True,
        )
        return preds, fitted

    # 1. Core runs -------------------------------------------------------------------------------
    for site_set in site_sets:
        for cut in spec["cutoffs"]:
            for modality_set in cfg["comparison"]["modality_sets"]:
                features = feature_list(groups, prefix, modality_set, latest)
                for model in models:
                    runs.append(
                        run(site_set, cut["name"], modality_set, model, features, "latest")[0]
                    )
    predictions = pd.concat(runs, ignore_index=True)

    info = {"inputs": {p.as_posix(): sha256(p) for p in inputs}, "target": target, "seed": seed}
    if not args.core_only:
        # 2. Selection on inner scores only ----------------------------------------
        sel = cfg["selection"]["select_on"]
        sel_cut = primary if sel["cutoff"] == "primary" else sel["cutoff"]
        sel_mod = list(sel["modality"])
        pool = predictions[
            (predictions["site_set"] == sel["site_set"])
            & (predictions["cutoff"] == sel_cut)
            & (predictions["modality"] == "+".join(sel_mod))
            & (predictions["variant"] == "latest")
        ]
        chosen, scores = select_by_inner_score(pool, cfg["selection"]["exclude_models"])
        print(f"\nSelected model (mean inner RMSE): {chosen}  {scores.round(2).to_dict()}\n")
        info["selection"] = {
            "select_on": {**sel, "cutoff": sel_cut},
            "chosen": chosen,
            "mean_inner_rmse": scores.to_dict(),
        }

        # 3. Ablations ----------------------------------------
        for variant, ab in cfg["ablations"].items():
            for modality_set in cfg["comparison"]["modality_sets"]:
                patterns = latest + ab.get("feature_groups", [])
                features = feature_list(
                    groups, prefix, modality_set, patterns, ab.get("context_columns", [])
                )
                runs.append(run("all", primary, modality_set, chosen, features, variant)[0])
        predictions = pd.concat(runs, ignore_index=True)

        # 4. Demo model ----------------------------------------
        features = feature_list(groups, prefix, sel_mod, latest)
        demo_preds, fitted = run(sel["site_set"], sel_cut, sel_mod, chosen, features, "latest")
        saved = pool[pool["model"] == chosen].sort_values("plot_id")["y_pred"].to_numpy()
        if not np.allclose(demo_preds.sort_values("plot_id")["y_pred"].to_numpy(), saved):
            sys.exit("Refitted demo model does not reproduce its saved predictions.")
        demo_dir = Path(cfg["demo_model"]["out_dir"])
        demo_dir.mkdir(parents=True, exist_ok=True)
        folds = {}
        for k, model in fitted.items():
            rows = demo_preds[demo_preds["fold"] == k]
            loc = rows["location"].iloc[0]
            path = demo_dir / f"fold_{k}_{loc}.joblib"
            joblib.dump(model, path, compress=3)
            folds[str(k)] = {
                "test_location": loc,
                "file": path.name,
                "params": json.loads(rows["params"].iloc[0]),
                "inner_rmse": float(rows["inner_rmse"].iloc[0]),
                "n_test_plots": int(len(rows)),
            }
        model_info = {
            "model": chosen,
            "site_set": sel["site_set"],
            "cutoff": sel_cut,
            "modality": "+".join(sel_mod),
            "variant": "latest",
            "features": features,
            "target": target,
            "target_unit": spec.get("target_unit"),
            "usage": "predict a plot with the fold whose test_location is the plot's location",
            "folds": folds,
            "inputs": info["inputs"],
            "versions": {"scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
        }
        (demo_dir / "model_info.json").write_text(json.dumps(model_info, indent=2) + "\n", "utf-8")
        print(f"Demo model ({chosen}, {len(fitted)} folds) -> {demo_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)
    info.update(
        {
            "target_unit": spec.get("target_unit"),
            "models": models,
            "site_sets": {k: sorted(v["location"].unique()) for k, v in site_sets.items()},
            "modality_sets": cfg["comparison"]["modality_sets"],
            "feature_group": cfg["runs"]["feature_group"],
            "ablations": None if args.core_only else cfg["ablations"],
            "versions": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
            },
            "n_predictions": int(len(predictions)),
            "runtime_s": round(time.time() - start, 1),
        }
    )
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"{len(predictions)} predictions -> {out_dir / 'predictions.parquet'}")


if __name__ == "__main__":
    main()
