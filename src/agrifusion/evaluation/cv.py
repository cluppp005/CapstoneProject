"""Leave-one-location-out training with tuning restricted to the training locations.

For each outer fold (one held-out location):
1. take the training rows (all other locations);
2. if the model has a grid, choose its settings by leave-one-location-out over those training
   locations (each inner fold holds out one training site), scored by RMSE averaged over the
   inner held-out sites; then refit the chosen settings on all training rows;
3. predict the held-out location once.
The held-out location is never used for imputation, scaling, tuning or model choice.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import Pipeline

from agrifusion.models.registry import make_pipeline

PREDICTION_COLUMNS = [
    "plot_id", "location", "genotype", "fold", "y_true", "y_pred", "params", "inner_rmse",
]  # fmt: skip


def grid_size(grid: dict[str, list] | None) -> int:
    return int(np.prod([len(v) for v in (grid or {}).values()])) if grid else 1


def fit_tuned(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    name: str,
    grid: dict[str, list] | None,
    seed: int,
    n_jobs: int = 1,
) -> tuple[Pipeline, dict[str, Any], float]:
    """Fit `name` on (X, y); with a grid, tune by leave-one-group-out over `groups` first.

    Returns the fitted pipeline, the chosen parameters and the inner RMSE (NaN without a grid).
    """
    if grid_size(grid) == 1:
        params = {k: v[0] for k, v in (grid or {}).items()}
        return make_pipeline(name, params, seed).fit(X, y), params, float("nan")
    if len(np.unique(groups)) < 2:
        raise ValueError("tuning needs at least two training locations")
    search = GridSearchCV(
        make_pipeline(name, seed=seed),
        {f"model__{k}": list(v) for k, v in grid.items()},
        cv=LeaveOneGroupOut(),
        scoring="neg_root_mean_squared_error",
        refit=True,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(X, y, groups=groups)
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return search.best_estimator_, params, float(-search.best_score_)


def run_lolo(
    data: pd.DataFrame,
    folds: pd.DataFrame,
    features: list[str],
    target: str,
    name: str,
    grid: dict[str, list] | None = None,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, dict[int, Pipeline]]:
    """Outer leave-one-location-out run of one model on one feature set.

    `data`: one row per plot (one cut-off) with `features` and `target`.
    `folds`: the frozen LOLO split (plot_id, location, genotype, fold), possibly with locations
    removed for a sensitivity analysis; only its plots are used.
    Returns per-plot test predictions and the fitted model of every outer fold.
    """
    if data["plot_id"].duplicated().any():
        raise ValueError("data must have one row per plot (select a single cut-off)")
    missing = set(folds["plot_id"]) - set(data["plot_id"])
    if missing:
        raise ValueError(f"{len(missing)} split plots missing from the data")
    cols = ["plot_id", *features, target]
    rows = folds[["plot_id", "location", "genotype", "fold"]].merge(
        data[cols], on="plot_id", how="left", validate="one_to_one"
    )
    X = rows[features].to_numpy(dtype=float)
    y = rows[target].to_numpy(dtype=float)
    loc = rows["location"].to_numpy()

    preds, models = [], {}
    for k in sorted(rows["fold"].unique()):
        test = (rows["fold"] == k).to_numpy()
        train = ~test
        if set(loc[test]) & set(loc[train]):
            raise ValueError(f"fold {k}: test location also in training")
        model, params, inner = fit_tuned(X[train], y[train], loc[train], name, grid, seed, n_jobs)
        out = rows.loc[test, ["plot_id", "location", "genotype", "fold"]].copy()
        out["y_true"] = y[test]
        out["y_pred"] = model.predict(X[test])
        out["params"] = json.dumps(params, sort_keys=True, default=float)
        out["inner_rmse"] = inner
        preds.append(out)
        models[int(k)] = model
    return pd.concat(preds, ignore_index=True)[PREDICTION_COLUMNS], models


def select_by_inner_score(
    predictions: pd.DataFrame, exclude_models: list[str] | tuple[str, ...] = ()
) -> tuple[str, pd.Series]:
    """Model with the lowest mean inner RMSE over outer folds. Uses only `inner_rmse`.

    `predictions` must hold the runs to choose from (one site set, cut-off, modality and variant).
    Test-set columns (`y_true`, `y_pred`) are never read. Returns the model name and the mean
    inner RMSE of every candidate.
    """
    cands = predictions[~predictions["model"].isin(exclude_models)]
    per_fold = cands.groupby(["model", "fold"])["inner_rmse"].first()
    if per_fold.isna().any():
        raise ValueError(f"no inner score for {sorted(per_fold[per_fold.isna()].index)}")
    if cands.groupby(["model", "fold"]).ngroups == 0:
        raise ValueError("no candidate models")
    scores = per_fold.groupby(level="model").mean().sort_values()
    return str(scores.index[0]), scores
