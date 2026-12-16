"""The demo always uses the model that held the plot's site out, and keeps yields apart."""

import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from agrifusion.app.bundle import (
    DemoBundle,
    descending_rank,
    enlarge,
    render_satellite,
    render_uav,
)
from agrifusion.imagery.readers import PlotImage


def test_predicts_with_the_model_that_never_saw_the_site(root):
    bundle = DemoBundle(root)
    a, b = bundle.predict("A-e-3-1"), bundle.predict("B-e-0-1")
    assert a.y_pred == pytest.approx(1003) and a.held_out_site == "A"
    assert b.y_pred == pytest.approx(2000) and b.held_out_site == "B"


def test_rank_is_within_the_site(root):
    bundle = DemoBundle(root)
    top, bottom = bundle.predict("A-e-3-1"), bundle.predict("A-e-0-1")
    assert (top.rank, top.n_site, top.top_percent) == (1, 4, 25.0)
    assert bottom.rank == 4
    truth = bundle.reveal("A-e-3-1")  # measured order is the reverse of the predicted one
    assert (truth.y_true, truth.rank, truth.n_site) == (-3.0, 4, 4)
    assert descending_rank(pd.Series({"x": 5, "y": 5, "z": 1}), "y") == 1


def test_prediction_never_reads_measured_yields(root, monkeypatch):
    bundle = DemoBundle(root)
    read = pd.read_parquet

    def guarded(path, *args, **kwargs):
        assert "ground_truth" not in str(path), "prediction opened the measured yields"
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    bundle.predict("A-e-1-1")
    DemoBundle(root)
    with pytest.raises(AssertionError, match="measured yields"):
        bundle.reveal("A-e-1-1")
    assert not [c for c in bundle.plots if "yield" in c.lower()]


def test_site_table_for_the_reveal_pairs_the_right_plots(root):
    site = DemoBundle(root).reveal_site("A")
    assert site.loc["A-e-2-1"].to_dict() == {"y_pred": pytest.approx(1002), "y_true": -2.0}


def test_site_without_a_held_out_model_is_refused(root):
    bundle = DemoBundle(root)
    bundle.model_info["folds"].pop("0")
    with pytest.raises(ValueError, match="held out A"):
        bundle.predict("A-e-1-1")


def test_plot_list_does_not_follow_yield_or_file_order(root):
    assert DemoBundle(root).plot_ids("A") == [f"A-e-{i}-1" for i in range(4)]


def test_damaged_or_missing_bundle_is_reported(root, tmp_path_factory):
    with pytest.raises(FileNotFoundError, match="build_demo_bundle"):
        DemoBundle(tmp_path_factory.mktemp("empty"))
    copy = tmp_path_factory.mktemp("x") / "bundle"
    shutil.copytree(root, copy)
    joblib.dump(DummyRegressor(), copy / "models" / "fold_0.joblib")
    with pytest.raises(ValueError, match="fold_0"):
        DemoBundle(copy)


def test_version_mismatch_is_reported(root):
    bundle = DemoBundle(root)
    assert bundle.version_problem() is None
    bundle.model_info["versions"]["scikit-learn"] = "0.0"
    assert "0.0" in bundle.version_problem()


def test_enlarged_pixels_stay_sharp():
    big = enlarge(np.arange(12).reshape(2, 2, 3), 5)
    assert big.shape == (6, 6, 3)
    assert (big[:3, :3] == [0, 1, 2]).all()


def test_rendering_keeps_uav_colours_and_shares_the_satellite_stretch():
    valid = np.array([[True, False]])
    uav = PlotImage(np.full((3, 1, 2), 51, np.uint8), valid, ["R", "G", "B"])
    shown = render_uav(uav)
    assert (shown[0, 0] == 51).all() and (shown[0, 1] == 217).all()  # padding is grey

    def sat(value):
        return PlotImage(np.full((3, 2, 2), value, np.uint16), np.full((2, 2), True), list("RGB"))

    low, high = render_satellite([sat(100), sat(900)], list("RGB"), linked=True, min_height=2)
    assert low.max() == 0 and high.min() == 255  # separate stretches would hide the difference
