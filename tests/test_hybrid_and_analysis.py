"""Hybrid baseline never sees its own or the held-out site's yields; analysis helpers are right."""

import numpy as np
import pandas as pd
import pytest

from agrifusion.evaluation.analysis import bootstrap_site_mean_r, level_and_spread_error, partial_r
from agrifusion.evaluation.hybrid import hybrid_effect, out_of_site_effect, run_lolo_hybrid
from agrifusion.evaluation.replication import paper_features, run_within_site, squared_r
from agrifusion.evaluation.splits import genotype_folds, lolo_folds


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    rows = []
    for loc, level in {"A": 40, "B": 130, "C": 150, "D": 160}.items():
        for g in range(10):
            for r in range(3):
                rows.append(
                    {"plot_id": f"{loc}-{g}-{r}", "location": loc, "genotype": f"G{g}",
                     "f": rng.normal(), "y": level + 5.0 * g + rng.normal()}
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_hybrid_effect_is_relative_to_each_site():
    effect = hybrid_effect(
        np.array(["x", "z", "new"]),
        np.array(["x", "z", "x", "z"]),
        np.array(["A", "A", "B", "B"]),
        np.array([10.0, 20.0, 100.0, 130.0]),
    )
    assert effect.tolist() == [-10.0, 10.0, 0.0]


def test_out_of_site_effect_ignores_own_site_yields(data):
    g, loc, y = (data[c].to_numpy() for c in ("genotype", "location", "y"))
    poisoned = y.copy()
    own = loc == "A"
    poisoned[own] = np.arange(own.sum()) * 1e4
    np.testing.assert_allclose(
        out_of_site_effect(g, loc, y)[own], out_of_site_effect(g, loc, poisoned)[own]
    )


@pytest.mark.parametrize("name", ["hybrid_mean", "ridge_hybrid"])
def test_held_out_yields_never_influence_hybrid_predictions(data, name):
    folds = lolo_folds(data)
    feats = [] if name == "hybrid_mean" else ["f"]
    base = run_lolo_hybrid(data, folds, feats, "y", name, [0.1, 10.0])
    assert sorted(base["plot_id"]) == sorted(data["plot_id"])
    for loc in "ABCD":
        poisoned = data.assign(y=data["y"].where(data["location"] != loc, 1e6))
        got = run_lolo_hybrid(poisoned, folds, feats, "y", name, [0.1, 10.0])
        here = base["location"] == loc
        np.testing.assert_allclose(got.loc[here, "y_pred"], base.loc[here, "y_pred"])
        assert np.corrcoef(base.loc[here, "y_true"], base.loc[here, "y_pred"])[0, 1] > 0.9


def test_paper_features_merge_first_timepoints_only():
    rows = [
        {"plot_id": p, "timepoint": tp, "red_mean": tp, "red_median": tp, "red_std": 9.0,
         "paper_sum_red": 10 * tp}
        for p in ("a", "b") for tp in range(1, 7)
    ]  # fmt: skip
    wide = paper_features(pd.DataFrame(rows))
    assert wide.shape == (2, 9)
    assert wide.loc["a", "paper_sum_red__tp3"] == 30
    assert not any("std" in c or "tp4" in c for c in wide)


def test_within_site_replication_predicts_every_plot_once(data):
    folds = genotype_folds(data, 5, 42)
    by_id = data.set_index("plot_id")
    preds = run_within_site(by_id[["f"]], by_id["y"], folds, {"n_estimators": 5}, 42)
    assert sorted(preds["plot_id"]) == sorted(data["plot_id"])
    assert squared_r(preds)["n"].tolist() == [30] * 4


def test_bootstrap_is_paired_and_centred(data):
    rng = np.random.default_rng(1)
    run = data.rename(columns={"y": "y_true"}).assign(
        y_pred=data["y"] + rng.normal(0, 15, len(data))
    )
    boot = bootstrap_site_mean_r({"a": run, "same": run}, n_boot=500)
    assert (boot["a"] == boot["same"]).all()
    point = np.mean([g["y_true"].corr(g["y_pred"]) for _, g in run.groupby("location")])
    assert abs(boot["a"].mean() - point) < 0.05


def test_partial_r_removes_the_control():
    rng = np.random.default_rng(2)
    c, noise = rng.normal(size=(2, 2000))
    y = c + noise
    assert abs(partial_r(y, c + rng.normal(size=2000), c)) < 0.07
    assert partial_r(y, noise, c) == pytest.approx(1.0)


def test_error_decomposition_separates_level_from_spread():
    p = pd.DataFrame({"location": "A", "y_true": [1.0, 2.0, 3.0], "y_pred": [11.0, 12.0, 13.0]})
    row = level_and_spread_error(p).iloc[0]
    assert row["bias"] == 10 and row["level_share_of_mse"] == 1 and row["rmse_without_bias"] == 0
