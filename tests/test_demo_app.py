"""The app runs, shows measured yields only on request, and its statements follow the numbers."""

import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agrifusion.app import views

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(root, monkeypatch):
    monkeypatch.setenv("AGRIFUSION_DEMO_DIR", str(root))
    at = AppTest.from_file(str(REPO / "app/streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def _select(at, site):
    at.selectbox(key="site").select(site).run()
    assert not at.exception


def test_predict_then_reveal(app):
    assert not app.metric  # nothing predicted yet
    app.button(key="predict").click().run()
    shown = _metrics(app)
    assert shown["Predicted yield"] == "1000 bu/acre"
    assert "Measured yield" not in shown
    app.button(key="reveal").click().run()
    shown = _metrics(app)
    assert shown["Measured yield"] == "0 bu/acre" and shown["Prediction error"] == "1000 bu/acre"
    assert not app.exception


def test_changing_plot_hides_prediction_and_truth(app):
    app.button(key="predict").click().run()
    app.button(key="reveal").click().run()
    app.selectbox(key="plot_A").select("A-e-2-1").run()
    assert not app.metric
    app.button(key="predict").click().run()
    assert "Measured yield" not in _metrics(app)  # an earlier reveal must not carry over


def test_predicting_again_hides_the_truth(app):
    app.button(key="predict").click().run()
    app.button(key="reveal").click().run()
    app.button(key="predict").click().run()
    assert "Measured yield" not in _metrics(app)


def test_warnings_follow_the_data(app):
    texts = [w.value for w in app.warning]  # plot A-e-0-1: unreliable UAV and a solar panel
    assert any("colour cast" in t for t in texts) and any("solar panel" in t for t in texts)
    app.button(key="predict").click().run()
    assert "does not work at A" in app.error[0].value
    _select(app, "B")
    assert not app.warning
    app.button(key="predict").click().run()
    assert "informative at B" in app.success[0].value and not app.error


def test_every_measure_and_site_set_renders(app):
    for name in views.METRICS:
        app.segmented_control(key="metric").set_value(name).run()
        assert not app.exception
    app.segmented_control(key="site_set").set_value("Without Scottsbluff").run()
    assert not app.exception


def test_missing_bundle_shows_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRIFUSION_DEMO_DIR", str(tmp_path / "nowhere"))
    at = AppTest.from_file(str(REPO / "app/streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and "build_demo_bundle" in at.error[0].value


def test_app_is_local_only_and_cannot_be_deployed_from_the_page():
    cfg = tomllib.loads((REPO / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "localhost"
    assert cfg["client"]["toolbarMode"] == "minimal"
    assert cfg["browser"]["gatherUsageStats"] is False


@pytest.mark.parametrize(
    "rank,n,text",
    [(1, 500, "Top 1%"), (103, 504, "Top 20%"), (50, 100, "Top 50%"), (327, 487, "Bottom 33%"),
     (500, 500, "Bottom 1%")],
)  # fmt: skip
def test_describe_rank(rank, n, text):
    assert views.describe_rank(rank, n) == text
    with pytest.raises(ValueError):
        views.describe_rank(n + 1, n)


def test_verdict_thresholds():
    assert views.ranking_verdict("X", 0.54).useful
    assert "weak" in views.ranking_verdict("X", 0.3).text
    assert "does not work" in views.ranking_verdict("X", -0.08).text


def test_a_difference_is_claimed_only_if_the_interval_excludes_zero():
    def say(lo, hi):
        row = {"run": "P", "minus": "Q", "difference": (lo + hi) / 2, "lo": lo, "hi": hi}
        return views.difference_statement(pd.Series(row))

    assert "better than" in say(0.01, 0.2)
    assert "worse than" in say(-0.2, -0.01)
    assert "No clear difference" in say(-0.03, 0.04)


def test_comparison_table_has_every_input_and_plot_counts(root):
    metrics = pd.read_csv(root / "results/metrics.csv")
    table = views.comparison_table(metrics, "all", "pearson_r", "ridge")
    assert list(table.index) == [views.BASELINE, *views.INPUTS]
    assert list(table.columns) == ["A (4)", "B (4)", "Mean of sites"]
    assert table.loc["UAV", "B (4)"] == pytest.approx(1)
    assert table.loc[views.BASELINE].isna().all()


def test_launcher_stops_without_a_bundle(tmp_path):
    import os
    import subprocess

    run = subprocess.run(
        [sys.executable, str(REPO / "scripts/run_demo.py")],
        env={**os.environ, "AGRIFUSION_DEMO_DIR": str(tmp_path)}, capture_output=True, text=True,
        timeout=60,
    )  # fmt: skip
    assert run.returncode != 0 and "build_demo_bundle" in run.stderr
