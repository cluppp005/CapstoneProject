"""Metrics match hand-computed values; comparisons are checked to use identical test plots."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from agrifusion.evaluation.metrics import (
    POOLED,
    SITE_MEAN,
    check_predictions,
    metrics_table,
    regression_metrics,
)


def test_known_values():
    m = regression_metrics([1, 2, 3, 4], [2, 3, 4, 5])  # perfect order, +1 bias
    assert m["n"] == 4
    assert m["mae"] == 1 and m["rmse"] == 1 and m["bias"] == 1
    assert m["r2"] == pytest.approx(1 - 4 / 5)
    assert m["pearson_r"] == pytest.approx(1) and m["spearman_r"] == pytest.approx(1)


def test_agrees_with_scikit_learn():
    rng = np.random.default_rng(0)
    t, p = rng.normal(100, 30, 50), rng.normal(100, 30, 50)
    m = regression_metrics(t, p)
    assert m["mae"] == pytest.approx(mean_absolute_error(t, p))
    assert m["rmse"] == pytest.approx(root_mean_squared_error(t, p))
    assert m["r2"] == pytest.approx(r2_score(t, p))
    assert m["pearson_r2"] == pytest.approx(np.corrcoef(t, p)[0, 1] ** 2)


def test_paper_r2_ignores_bias_but_sklearn_r2_does_not():
    t = np.array([10.0, 20.0, 30.0, 40.0])
    m = regression_metrics(t, t + 100)  # right order, every value 100 too high
    assert m["pearson_r2"] == pytest.approx(1)
    assert m["r2"] < -10


def test_squaring_hides_a_negative_correlation():
    m = regression_metrics([1, 2, 3], [3, 2, 1])
    assert m["pearson_r"] == pytest.approx(-1) and m["pearson_r2"] == pytest.approx(1)


def test_constant_prediction_has_undefined_correlation():
    m = regression_metrics([1.0, 2.0, 3.0], [148.1234567] * 3)  # rounding must not give r = 0
    assert math.isnan(m["pearson_r"]) and math.isnan(m["spearman_r"])


def test_non_finite_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        regression_metrics([1, 2], [1, np.nan])


def _preds():
    rows = []
    for model, shift in (("a", 0.0), ("b", 5.0)):
        for loc, base in (("X", 40.0), ("Y", 150.0)):
            for i in range(4):
                rows.append(
                    {
                        "model": model,
                        "location": loc,
                        "plot_id": f"{loc}{i}",
                        "y_true": base + i,
                        "y_pred": base + i + shift,
                    }
                )
    return pd.DataFrame(rows)


def test_metrics_table_rows_per_location_site_mean_and_pooled():
    table = metrics_table(_preds(), by=["model"])
    assert list(table["location"].unique()) == ["X", "Y", SITE_MEAN, POOLED]
    b = table[table["model"] == "b"].set_index("location")
    assert b.loc["X", "mae"] == 5 and b.loc[SITE_MEAN, "mae"] == 5
    assert b.loc[SITE_MEAN, "n"] == 8 and b.loc[POOLED, "n"] == 8
    # Pooled r is high only because the two sites have different levels.
    assert b.loc[POOLED, "pearson_r"] > 0.99


def test_check_predictions_requires_identical_test_plots():
    preds = _preds()
    preds["site_set"] = "all"
    check_predictions(preds, within=["site_set"], across=["model"])
    with pytest.raises(ValueError, match="different test plots"):
        check_predictions(preds.iloc[1:], within=["site_set"], across=["model"])
    with pytest.raises(ValueError, match="more than once"):
        check_predictions(pd.concat([preds, preds.head(1)]), within=["site_set"], across=["model"])


def test_real_metrics_regenerate_from_saved_predictions():
    """Exit criterion M5: test metrics can be recomputed from predictions.parquet alone."""
    import hashlib
    import json
    from pathlib import Path

    pred_path = Path("outputs/predictions/predictions.parquet")
    json_path = Path("outputs/metrics/metrics.json")
    if not (pred_path.is_file() and json_path.is_file()):
        pytest.skip("predictions or metrics not built")
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    if saved["source_sha256"] != hashlib.sha256(pred_path.read_bytes()).hexdigest():
        pytest.skip("metrics.json is from an older predictions file; rerun scripts/evaluate.py")
    preds = pd.read_parquet(pred_path)
    if "variant" not in preds.columns:
        preds["variant"] = "latest"
    run = ["site_set", "cutoff", "modality", "model", "variant"]
    check_predictions(preds, within=run[:2], across=run[2:])
    fresh = metrics_table(preds, by=run)
    pd.testing.assert_frame_equal(
        fresh.reset_index(drop=True),
        pd.DataFrame(saved["records"])[fresh.columns].astype(fresh.dtypes.to_dict()),
        check_exact=False,
        rtol=1e-9,
    )
