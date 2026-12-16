"""Leave-one-location-out training never lets the held-out location influence the model."""

import json

import numpy as np
import pandas as pd
import pytest

from agrifusion.evaluation.cv import fit_tuned, run_lolo, select_by_inner_score
from agrifusion.evaluation.splits import exclude_locations, lolo_folds
from agrifusion.models.registry import MODEL_NAMES, make_pipeline

LOCS = ("A", "B", "C", "D")
LEVEL = {"A": 40.0, "B": 130.0, "C": 150.0, "D": 160.0}
FEATURES = ["f1", "f2", "f3"]


def _data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for loc in LOCS:
        for i in range(n):
            f = rng.normal(size=3)
            rows.append(
                {
                    "plot_id": f"{loc}-e-{i}-1",
                    "location": loc,
                    "genotype": f"G{i % 10}",
                    "f1": f[0],
                    "f2": f[1],
                    "f3": f[2],
                    "y": LEVEL[loc] + 10 * f[0] + rng.normal(),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def data():
    return _data()


@pytest.fixture
def folds(data):
    return lolo_folds(data)


def test_every_plot_predicted_once_by_a_model_that_never_saw_its_site(data, folds):
    preds, models = run_lolo(data, folds, FEATURES, "y", "ridge", {"alpha": [0.1, 10.0]})
    assert sorted(preds["plot_id"]) == sorted(data["plot_id"])
    assert set(models) == set(folds["fold"])
    assert (preds.groupby("location")["fold"].nunique() == 1).all()
    assert json.loads(preds["params"].iloc[0])["alpha"] in (0.1, 10.0)
    assert preds["inner_rmse"].notna().all()


def test_naive_mean_predicts_mean_of_training_locations_only(data, folds):
    preds, _ = run_lolo(data, folds, FEATURES, "y", "naive_mean")
    for loc in LOCS:
        expected = data.loc[data["location"] != loc, "y"].mean()
        assert np.allclose(preds.loc[preds["location"] == loc, "y_pred"], expected)


@pytest.mark.parametrize(
    "model,grid",
    [
        ("naive_median", None),
        ("ridge", {"alpha": [0.1, 100.0]}),
        ("random_forest", {"min_samples_leaf": [1, 20], "n_estimators": [20]}),
    ],
)
def test_test_targets_never_influence_test_predictions(data, folds, model, grid):
    """Sentinel: replace one site's yields with an absurd value. That site's predictions come from
    the fold that holds it out, so they must not change at all."""
    base, _ = run_lolo(data, folds, FEATURES, "y", model, grid)
    for loc in LOCS:
        poisoned = data.copy()
        poisoned.loc[poisoned["location"] == loc, "y"] = 1e6
        preds, _ = run_lolo(poisoned, folds, FEATURES, "y", model, grid)
        got = preds[preds["location"] == loc].set_index("plot_id")["y_pred"].sort_index()
        want = base[base["location"] == loc].set_index("plot_id")["y_pred"].sort_index()
        np.testing.assert_allclose(got.values, want.values)


def test_test_features_never_influence_the_fitted_model(data, folds):
    """Scaling and imputation are fitted on training rows: changing the held-out site's features
    leaves the fold's fitted model unchanged."""
    _, m1 = run_lolo(data, folds, FEATURES, "y", "ridge", {"alpha": [1.0]})
    shifted = data.copy()
    shifted.loc[shifted["location"] == "A", FEATURES] *= 1000
    _, m2 = run_lolo(shifted, folds, FEATURES, "y", "ridge", {"alpha": [1.0]})
    fold_a = int(folds.loc[folds["location"] == "A", "fold"].iloc[0])
    probe = np.random.default_rng(1).normal(size=(5, 3))
    np.testing.assert_allclose(m1[fold_a].predict(probe), m2[fold_a].predict(probe))


def test_excluded_location_is_neither_trained_nor_tested(data, folds):
    preds, models = run_lolo(data, exclude_locations(folds, ["D"]), FEATURES, "y", "naive_mean")
    assert "D" not in set(preds["location"])
    expected = data.loc[data["location"].isin(["B", "C"]), "y"].mean()  # fold A trains on B, C
    assert np.allclose(preds.loc[preds["location"] == "A", "y_pred"], expected)
    assert len(models) == 3


def test_tuning_uses_only_training_locations():
    data = _data()
    X, y, g = data[FEATURES].to_numpy(), data["y"].to_numpy(), data["location"].to_numpy()
    with pytest.raises(ValueError, match="two training locations"):
        fit_tuned(X[:30], y[:30], g[:30], "ridge", {"alpha": [1.0, 2.0]}, 42)
    _, params, inner = fit_tuned(X, y, g, "ridge", {"alpha": [0.01, 1e6]}, 42)
    assert params == {"alpha": 0.01} and inner > 0  # 1e6 shrinks every slope to ~0


def test_missing_values_are_imputed_from_training_rows(data, folds):
    holey = data.copy()
    holey.loc[holey["location"] == "A", "f2"] = np.nan  # whole column missing in one site
    preds, _ = run_lolo(holey, folds, FEATURES, "y", "ridge", {"alpha": [1.0]})
    assert np.isfinite(preds["y_pred"]).all()


def test_rows_must_be_one_per_plot(data, folds):
    with pytest.raises(ValueError, match="one row per plot"):
        run_lolo(pd.concat([data, data.head(1)]), folds, FEATURES, "y", "ridge")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_registered_model_fits(data, name):
    model = make_pipeline(
        name, {"n_estimators": 10} if name in ("random_forest", "xgboost") else {}
    )
    model.fit(data[FEATURES].to_numpy(), data["y"].to_numpy())
    assert model.predict(data[FEATURES].to_numpy()[:3]).shape == (3,)
    with pytest.raises(ValueError, match="unknown model"):
        make_pipeline("magic")


def _scored(inner, test_error):
    """Predictions of two models over two folds with given inner RMSE and test error."""
    rows = []
    for model in ("m1", "m2"):
        for fold in (0, 1):
            for i in range(3):
                rows.append(
                    {
                        "model": model,
                        "fold": fold,
                        "plot_id": f"{fold}-{i}",
                        "inner_rmse": inner[model][fold],
                        "y_true": 100.0,
                        "y_pred": 100.0 + test_error[model],
                    }
                )
    return pd.DataFrame(rows)


def test_selection_uses_inner_scores_never_test_scores():
    # m1 tunes better but tests worse: selection must still pick m1.
    preds = _scored({"m1": [10.0, 12.0], "m2": [20.0, 22.0]}, {"m1": 50.0, "m2": 0.0})
    chosen, scores = select_by_inner_score(preds)
    assert chosen == "m1"
    assert scores.to_dict() == {"m1": 11.0, "m2": 21.0}
    assert select_by_inner_score(preds, exclude_models=["m1"])[0] == "m2"


def test_selection_rejects_models_without_inner_score():
    preds = _scored({"m1": [10.0, float("nan")], "m2": [20.0, 22.0]}, {"m1": 0.0, "m2": 0.0})
    with pytest.raises(ValueError, match="no inner score"):
        select_by_inner_score(preds)
