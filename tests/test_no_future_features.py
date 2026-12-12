"""No feature acquired after the cut-off and no yield-derived inputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from agrifusion.data.ml_dataset import (
    Cutoff,
    aggregate_modality,
    build_ml_dataset,
    check_feature_names,
    feature_columns,
    feature_groups,
    parse_cutoffs,
    validate_ml_dataset,
)

META = ["plot_id", "location", "timepoint", "acquisition_date", "days_after_planting"]
CFG = yaml.safe_load(Path("configs/ml_dataset.yaml").read_text(encoding="utf-8"))
MID = Cutoff("mid", pd.Timestamp("2022-08-12"), primary=True)
EARLY = Cutoff("early", pd.Timestamp("2022-07-28"))


def _table(dates_by_loc, n_plots=3):
    """Feature table: f = day of year (so the chosen image is identifiable), g = plot number."""
    rows = []
    for loc, dates in dates_by_loc.items():
        for i in range(n_plots):
            for tp, d in enumerate(dates, start=1):
                ts = pd.Timestamp(d)
                rows.append(
                    {
                        "plot_id": f"{loc}-e-{i}-1",
                        "location": loc,
                        "timepoint": tp,
                        "acquisition_date": ts,
                        "days_after_planting": (ts - pd.Timestamp("2022-05-20")).days,
                        "f": float(ts.day_of_year),
                        "g": float(i),
                        "paper_sum_red": 1e6,
                        "low_valid": False,
                    }
                )
    return pd.DataFrame(rows)


def _plots(locs=("A", "B"), n_plots=3):
    return pd.DataFrame(
        [
            {
                "plot_id": f"{loc}-e-{i}-1",
                "location": loc,
                "genotype": f"G{i}",
                "yieldPerAcre": 100.0 + i,
            }
            for loc in locs
            for i in range(n_plots)
        ]
    )


@pytest.fixture
def tables():
    uav = _table(
        {
            "A": ["2022-07-12", "2022-07-26", "2022-08-10"],
            "B": ["2022-07-13", "2022-07-28", "2022-08-04"],
        }
    )
    sat = _table(
        {
            "A": ["2022-07-15", "2022-08-10", "2022-09-11"],  # 09-11 is after both cut-offs
            "B": ["2022-07-18", "2022-08-06", "2022-09-03"],
        }
    )
    feats = feature_columns(uav, META, CFG["exclude_feature_patterns"])
    return {"uav": (uav, feats), "sat": (sat, feats)}


def test_excluded_columns_are_not_features(tables):
    assert tables["uav"][1] == ["f", "g"]  # paper_sum_* and QC columns dropped


def test_latest_image_on_or_before_cutoff_is_used(tables):
    uav, feats = tables["uav"]
    agg = aggregate_modality(uav, feats, "uav", EARLY.date)
    a = agg.loc["A-e-0-1"]
    assert a["uav_source_date"] == pd.Timestamp("2022-07-26")
    assert a["uav__f"] == pd.Timestamp("2022-07-26").day_of_year
    assert a["uav_n_images"] == 2
    assert a["uav__f__mean"] == pytest.approx(np.mean([193, 207]))  # 07-12 and 07-26
    assert a["uav__f__change"] == 207 - 193
    # An image taken exactly on the cut-off date counts.
    assert agg.loc["B-e-0-1", "uav_source_date"] == pd.Timestamp("2022-07-28")


def test_image_after_cutoff_is_ignored(tables):
    uav, feats = tables["uav"]
    before = aggregate_modality(uav, feats, "uav", EARLY.date)
    future = uav.iloc[[0]].copy()
    future["acquisition_date"] = EARLY.date + pd.Timedelta(days=1)
    future["f"] = 1e9  # a value that would be impossible to miss
    after = aggregate_modality(pd.concat([uav, future]), feats, "uav", EARLY.date)
    pd.testing.assert_frame_equal(before, after)


def test_change_is_missing_with_a_single_image(tables):
    sat, feats = tables["sat"]
    agg = aggregate_modality(sat, feats, "sat", EARLY.date)
    assert (agg["sat_n_images"] == 1).all()
    assert agg["sat__f__change"].isna().all()
    assert (agg["sat__f__mean"] == agg["sat__f"]).all()


def test_dataset_rows_never_use_future_images(tables):
    df = build_ml_dataset(_plots(), tables, [MID, EARLY], "yieldPerAcre")
    groups = feature_groups({p: f for p, (_, f) in tables.items()})
    validate_ml_dataset(df, ["uav", "sat"], groups, "yieldPerAcre")
    assert len(df) == 2 * 6
    for p in ("uav", "sat"):
        assert (df[f"{p}_source_date"] <= df["cutoff_date"]).all()
    assert (df.loc[df["cutoff"] == "mid", "sat_source_date"] < pd.Timestamp("2022-09-01")).all()


def test_validate_catches_future_image(tables):
    df = build_ml_dataset(_plots(), tables, [MID], "yieldPerAcre")
    groups = feature_groups({p: f for p, (_, f) in tables.items()})
    df.loc[0, "sat_source_date"] = MID.date + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="after the cut-off"):
        validate_ml_dataset(df, ["uav", "sat"], groups, "yieldPerAcre")


def test_target_is_separate_and_does_not_affect_features(tables):
    plots = _plots()
    df1 = build_ml_dataset(plots, tables, [MID], "yieldPerAcre")
    shuffled = plots.assign(
        yieldPerAcre=plots["yieldPerAcre"].sample(frac=1, random_state=1).values * 7
    )
    df2 = build_ml_dataset(shuffled, tables, [MID], "yieldPerAcre")
    groups = feature_groups({p: f for p, (_, f) in tables.items()})
    feats = [c for cols in groups.values() for c in cols]
    assert "yieldPerAcre" not in feats
    assert df1.columns[-1] == "yieldPerAcre"
    pd.testing.assert_frame_equal(df1[feats], df2[feats])


def test_plot_without_image_before_cutoff_fails(tables):
    uav, feats = tables["uav"]
    late = uav[~((uav["plot_id"] == "A-e-0-1") & (uav["acquisition_date"] <= EARLY.date))]
    with pytest.raises(ValueError, match="no uav image"):
        build_ml_dataset(_plots(), {"uav": (late, feats)}, [EARLY], "yieldPerAcre")


def test_uav_reliable_flag():
    uav = _table({"A": ["2022-07-12"], "B": ["2022-07-13"]})
    df = build_ml_dataset(
        _plots(), {"uav": (uav, ["f"])}, [MID], "yieldPerAcre", uav_unreliable_locations=["B"]
    )
    assert df.groupby("location")["uav_reliable"].first().to_dict() == {"A": True, "B": False}


@pytest.mark.parametrize(
    "name",
    [
        "yieldPerAcre",
        "uav__daysToAnthesis",
        "GDDToAnthesis",
        "totalStandCount",
        "plotLength",
        "irrigationProvided",
        "sat__paper_sum_red",
        "uav__exg_gradient",
        "acquisition_date",
        "poundsOfNitrogenPerAcre",
    ],
)
def test_forbidden_names_are_rejected(name):
    with pytest.raises(ValueError, match="forbidden"):
        check_feature_names(["sat__ndvi_mean", name], CFG["forbidden_feature_substrings"])


def test_config_cutoffs_parse():
    cutoffs = parse_cutoffs(CFG["cutoffs"])
    assert [c.primary for c in cutoffs].count(True) == 1
    with pytest.raises(ValueError, match="primary"):
        parse_cutoffs([{"name": "a", "date": "2022-08-01"}])


# --- Checks on the real dataset (skipped until scripts/build_ml_dataset.py has run) -----------

REAL = Path("data/processed/datasets")


def test_real_dataset_has_no_future_or_forbidden_inputs():
    path, spec_path = REAL / "ml_dataset.parquet", REAL / "ml_dataset_features.json"
    if not (path.is_file() and spec_path.is_file()):
        pytest.skip("ml_dataset not built")
    df = pd.read_parquet(path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    groups, target = spec["feature_groups"], spec["target"]
    validate_ml_dataset(df, ["uav", "sat"], groups, target)
    check_feature_names(
        [c for cols in groups.values() for c in cols], CFG["forbidden_feature_substrings"]
    )
    assert len(df) == df["plot_id"].nunique() * len(spec["cutoffs"])
