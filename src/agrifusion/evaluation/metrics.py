"""Regression metrics, per location and pooled.

Two kinds of metric answer different questions under leave-one-location-out:
- absolute accuracy (MAE, RMSE, R² = scikit-learn's coefficient of determination, can be negative):
  is the predicted bu/acre right, including the site's overall level?
- ranking (Pearson r, its square = the source paper's "R²", Spearman r): are plots ordered
  correctly within the site, whatever the level?
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

POOLED = "ALL"  # all test plots together
SITE_MEAN = "SITE_MEAN"  # unweighted mean of the per-location metrics
METRIC_COLUMNS = ["n", "mae", "rmse", "r2", "pearson_r", "pearson_r2", "spearman_r", "bias"]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    # max == min, not std == 0: the std of identical floats can be ~1e-14 after rounding.
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")  # undefined, e.g. a constant (naive) prediction
    return float(np.corrcoef(a, b)[0, 1])


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    """MAE, RMSE, R², Pearson r and r², Spearman r and bias (mean of prediction − truth)."""
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if t.shape != p.shape or t.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D and the same length")
    if not (np.isfinite(t).all() and np.isfinite(p).all()):
        raise ValueError("non-finite values in y_true or y_pred")
    err = p - t
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r = _pearson(t, p)
    return {
        "n": int(len(t)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan"),
        "pearson_r": r,
        "pearson_r2": r**2,
        "spearman_r": _pearson(rankdata(t), rankdata(p)),
        "bias": float(np.mean(err)),
    }


def metrics_table(
    predictions: pd.DataFrame,
    by: list[str],
    location_col: str = "location",
    true_col: str = "y_true",
    pred_col: str = "y_pred",
) -> pd.DataFrame:
    """Metrics for every group in `by`: per location, their unweighted mean ('SITE_MEAN', with
    n = all plots) and pooled over all test plots ('ALL')."""
    rows = []
    for keys, grp in predictions.groupby(by, sort=True, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(by, keys, strict=True))
        for loc, sub in grp.groupby(location_col, sort=True):
            rows.append(
                {**base, location_col: loc, **regression_metrics(sub[true_col], sub[pred_col])}
            )
        per_loc = pd.DataFrame(rows[-grp[location_col].nunique() :])
        mean = per_loc[METRIC_COLUMNS].mean(numeric_only=True).to_dict()
        mean["n"] = int(per_loc["n"].sum())
        rows.append({**base, location_col: SITE_MEAN, **mean})
        rows.append(
            {**base, location_col: POOLED, **regression_metrics(grp[true_col], grp[pred_col])}
        )
    return pd.DataFrame(rows, columns=[*by, location_col, *METRIC_COLUMNS])


def check_predictions(
    predictions: pd.DataFrame, within: list[str], across: list[str], plot_col: str = "plot_id"
) -> None:
    """Raise unless every run predicts each plot once and runs that are compared share test plots.

    Runs are identified by `within + across`. Within each `within` group (e.g. site set x
    cut-off), every combination of `across` (e.g. modality x model) must cover the identical set
    of test plots, so modality comparisons use the same plots.
    """
    run = within + across
    dup = predictions.duplicated([*run, plot_col])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} plots predicted more than once in a run")
    for keys, grp in predictions.groupby(within, sort=True):
        sets = grp.groupby(across)[plot_col].apply(frozenset)
        if sets.nunique() != 1:
            sizes = sets.apply(len).to_dict()
            raise ValueError(f"runs in {keys} use different test plots: {sizes}")
