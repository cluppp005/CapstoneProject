"""Model factory: every model is a scikit-learn Pipeline, so preprocessing is fitted with it.

Steps: `impute` (median, fitted on training rows) -> `scale` (standardise; Ridge only) -> `model`.
Fitting the whole pipeline on a training fold guarantees that imputation values and scaling
statistics never see the test fold. Tuning parameters address the `model` step.
"""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("naive_mean", "naive_median", "ridge", "random_forest", "xgboost")


def make_pipeline(name: str, params: dict[str, Any] | None = None, seed: int = 42) -> Pipeline:
    """Unfitted pipeline for `name`; `params` are passed to the final estimator."""
    params = dict(params or {})
    if name in ("naive_mean", "naive_median"):
        # Predicts the training mean/median for every plot; ignores features.
        return Pipeline([("model", DummyRegressor(strategy=name.removeprefix("naive_")))])
    impute = ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    if name == "ridge":
        return Pipeline([impute, ("scale", StandardScaler()), ("model", Ridge(**params))])
    if name == "random_forest":
        params.setdefault("n_estimators", 500)
        params.setdefault("n_jobs", 1)
        return Pipeline([impute, ("model", RandomForestRegressor(random_state=seed, **params))])
    if name == "xgboost":
        from xgboost import XGBRegressor

        params.setdefault("n_jobs", 1)
        params.setdefault("tree_method", "hist")
        return Pipeline([impute, ("model", XGBRegressor(random_state=seed, **params))])
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
