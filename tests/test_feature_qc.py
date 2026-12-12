"""Feature QC helpers pair the right dates and compute correlations within sites."""

import numpy as np
import pandas as pd
import pytest

from agrifusion.features.qc import (
    nearest_date_pairs,
    pair_agreement,
    paired_values,
    season_medians,
    within_site_correlations,
)


def _feats(dates, values, loc="A", n=4):
    rows = []
    for d, v in zip(dates, values, strict=True):
        for i in range(n):
            rows.append(
                {
                    "plot_id": f"{loc}-x-{i}-1",
                    "location": loc,
                    "acquisition_date": pd.Timestamp(d),
                    "days_after_planting": 50,
                    "model_ready": True,
                    "gli_mean": v + i,
                    "f": float(i),
                }
            )
    return pd.DataFrame(rows)


def test_nearest_date_pairs_picks_closest_and_drops_far():
    uav = _feats(["2022-07-10", "2022-08-20"], [0, 0])
    sat = _feats(["2022-07-12", "2022-07-30", "2022-09-15"], [0, 0, 0])
    pairs = nearest_date_pairs(uav, sat, max_gap_days=5)
    assert len(pairs) == 1  # 08-20 is 10+ days from any satellite date
    assert pairs.iloc[0]["acquisition_date_sat"] == pd.Timestamp("2022-07-12")
    assert pairs.iloc[0]["gap_days"] == 2


def test_paired_values_and_agreement():
    uav = _feats(["2022-07-10"], [0.1])
    sat = _feats(["2022-07-12"], [0.3])
    pairs = nearest_date_pairs(uav, sat, 5)
    paired = paired_values(uav, sat, pairs, "gli_mean", "gli_mean")
    assert len(paired) == 4
    assert (paired["sat_value"] - paired["uav_value"]).round(6).eq(0.2).all()
    assert pair_agreement(paired)["pearson_r"].iloc[0] == pytest.approx(1.0)


def test_within_site_correlations_and_medians():
    feats = _feats(["2022-07-10"], [0.0])
    y = pd.Series([10.0, 20.0, 30.0, 40.0], index=[f"A-x-{i}-1" for i in range(4)])
    corr = within_site_correlations(feats, ["f"], y)
    assert corr["f"].iloc[0] == pytest.approx(1.0)
    med = season_medians(feats, ["f"])
    assert med["f"].iloc[0] == pytest.approx(1.5) and med["n"].iloc[0] == 4


def test_not_model_ready_rows_ignored():
    feats = _feats(["2022-07-10"], [0.0])
    feats.loc[0, "model_ready"] = False
    assert season_medians(feats, ["f"])["n"].iloc[0] == 3
    assert np.isfinite(season_medians(feats, ["f"])["f"].iloc[0])
