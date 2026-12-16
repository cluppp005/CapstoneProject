"""Within-site replication of Shrestha et al. (2025): their features, model and fold scheme."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agrifusion.models.registry import make_pipeline


def paper_features(table: pd.DataFrame, n_timepoints: int = 3) -> pd.DataFrame:
    """One row per plot: mean, median and sum of every paper layer, TP1..n side by side.

    Layers are those with a `paper_sum_` column (satellite 12 -> 36 features per time point,
    UAV 5 -> 15). Sums encode plot size: valid within one site only, never for LOLO.
    """
    layers = [c.removeprefix("paper_sum_") for c in table if c.startswith("paper_sum_")]
    cols = [c for x in layers for c in (f"{x}_mean", f"{x}_median", f"paper_sum_{x}")]
    use = table[table["timepoint"].between(1, n_timepoints)]
    wide = use.pivot(index="plot_id", columns="timepoint", values=cols)
    wide.columns = [f"{c}__tp{tp}" for c, tp in wide.columns]
    return wide


def run_within_site(
    features: pd.DataFrame, target: pd.Series, folds: pd.DataFrame, params: dict, seed: int
) -> pd.DataFrame:
    """Random Forest per site over the frozen within-site folds; one prediction per plot."""
    preds = []
    for (loc, fold), test in folds.groupby(["location", "fold"]):
        train = folds[(folds["location"] == loc) & (folds["fold"] != fold)]
        model = make_pipeline("random_forest", params, seed)
        model.fit(features.loc[train["plot_id"]].to_numpy(float), target.loc[train["plot_id"]])
        out = test[["plot_id", "location", "genotype", "fold"]].copy()
        out["y_true"] = target.loc[test["plot_id"]].to_numpy(float)
        out["y_pred"] = model.predict(features.loc[test["plot_id"]].to_numpy(float))
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def squared_r(preds: pd.DataFrame) -> pd.DataFrame:
    """Squared Pearson r per site: over all out-of-fold plots, and averaged over folds."""

    def r2(d: pd.DataFrame) -> float:
        return float(np.corrcoef(d["y_true"], d["y_pred"])[0, 1] ** 2)

    rows = []
    for loc, grp in preds.groupby("location"):
        per_fold = [r2(f) for _, f in grp.groupby("fold")]
        rows.append(
            {
                "location": loc,
                "n": len(grp),
                "r2_pooled_folds": r2(grp),
                "r2_mean_of_folds": float(np.mean(per_fold)),
                "r2_fold_min": min(per_fold),
                "r2_fold_max": max(per_fold),
            }
        )
    return pd.DataFrame(rows)
