"""Hybrid (genotype) baseline: does imagery add anything beyond knowing which hybrid it is?

Every hybrid was grown at every site, so the training sites show how a hybrid does relative to
its neighbours. `hybrid_effect` is that relative yield (bu/acre above the site mean), averaged
over sites. For training rows it is computed without the row's own site; otherwise the feature
would contain the row's own target.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from agrifusion.evaluation.cv import PREDICTION_COLUMNS
from agrifusion.models.registry import make_pipeline

HYBRID_MODELS = ("hybrid_mean", "ridge_hybrid")


def hybrid_effect(
    query: np.ndarray, genotype: np.ndarray, location: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Mean over sites of (hybrid's site mean - site mean); 0 for hybrids not in the reference."""
    ref = pd.DataFrame({"g": genotype, "loc": location, "y": y})
    ref["dev"] = ref["y"] - ref.groupby("loc")["y"].transform("mean")
    effect = ref.groupby(["g", "loc"])["dev"].mean().groupby(level="g").mean()
    return pd.Series(query).map(effect).fillna(0.0).to_numpy(dtype=float)


def out_of_site_effect(genotype: np.ndarray, location: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Hybrid effect of every row, computed from the other sites only."""
    if len(np.unique(location)) < 2:
        raise ValueError("needs at least two locations")
    out = np.zeros(len(y))
    for loc in np.unique(location):
        own = location == loc
        out[own] = hybrid_effect(genotype[own], genotype[~own], location[~own], y[~own])
    return out


def _fit_predict(X, g, loc, y, train, test, alpha, seed):
    """Ridge on images + hybrid effect, with the effect built from `train` rows only."""
    train_effect = out_of_site_effect(g[train], loc[train], y[train])
    test_effect = hybrid_effect(g[test], g[train], loc[train], y[train])
    model = make_pipeline("ridge", {"alpha": alpha}, seed)
    model.fit(np.column_stack([X[train], train_effect]), y[train])
    return model.predict(np.column_stack([X[test], test_effect]))


def run_lolo_hybrid(
    data: pd.DataFrame,
    folds: pd.DataFrame,
    features: list[str],
    target: str,
    name: str,
    alphas: list[float] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Leave-one-location-out predictions, same schema and tuning rule as `cv.run_lolo`.

    "hybrid_mean": training mean + hybrid effect; uses no image.
    "ridge_hybrid": Ridge on `features` plus the hybrid effect, alpha tuned on training sites.
    """
    if name not in HYBRID_MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {HYBRID_MODELS}")
    rows = folds[["plot_id", "location", "genotype", "fold"]].merge(
        data[["plot_id", *features, target]], on="plot_id", how="left", validate="one_to_one"
    )
    X = rows[features].to_numpy(dtype=float)
    y = rows[target].to_numpy(dtype=float)
    g, loc = rows["genotype"].to_numpy(), rows["location"].to_numpy()

    preds = []
    for k in sorted(rows["fold"].unique()):
        test = (rows["fold"] == k).to_numpy()
        train = ~test
        params, inner = {}, float("nan")
        if name == "hybrid_mean":
            y_pred = y[train].mean() + hybrid_effect(g[test], g[train], loc[train], y[train])
        else:
            scores = {}
            for alpha in alphas or [1.0]:
                errors = []
                for site in np.unique(loc[train]):
                    val = train & (loc == site)
                    p = _fit_predict(X, g, loc, y, train & ~val, val, alpha, seed)
                    errors.append(np.sqrt(np.mean((p - y[val]) ** 2)))
                scores[alpha] = float(np.mean(errors))
            best = min(scores, key=scores.get)
            params, inner = {"alpha": best}, scores[best]
            y_pred = _fit_predict(X, g, loc, y, train, test, best, seed)
        out = rows.loc[test, ["plot_id", "location", "genotype", "fold"]].copy()
        out["y_true"], out["y_pred"] = y[test], y_pred
        out["params"], out["inner_rmse"] = json.dumps(params), inner
        preds.append(out)
    return pd.concat(preds, ignore_index=True)[PREDICTION_COLUMNS]
