import io

import pandas as pd
import pytest

from agrifusion.data.ground_truth import (
    add_days_after_planting,
    load_collection_dates,
    load_ground_truth,
    normalize_experiment,
    parse_time_label,
)

ALIASES = {"hyrbrids": "hybrids"}


@pytest.mark.parametrize(
    "raw, expected",
    [("Hybrids", "hybrids"), ("hybrids", "hybrids"), ("Hyrbrids", "hybrids"), ("4231", "4231")],
)
def test_normalize_experiment(raw, expected):
    assert normalize_experiment(raw, ALIASES) == expected


def test_normalize_experiment_missing():
    assert normalize_experiment(float("nan")) is None
    assert normalize_experiment(None) is None


@pytest.mark.parametrize(
    "label, expected",
    [
        ("Satellite  TP1", ("pleiades", 1)),
        ("UAV TP3", ("uav", 3)),
        ("satellite tp6", ("pleiades", 6)),
    ],
)
def test_parse_time_label(label, expected):
    assert parse_time_label(label) == expected


def test_parse_time_label_rejects_unknown():
    with pytest.raises(ValueError):
        parse_time_label("Sentinel TP1")


def _xlsx(rows) -> bytes:
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=["Location", "Date", "Image time"]).to_excel(buf, index=False)
    return buf.getvalue()


def test_collection_dates_and_dap():
    raw = _xlsx(
        [
            ["Missouri Valley", "2022-07-13", "UAV  TP1"],
            ["Missouri Valley", "2022-07-21", "Satellite  TP2"],
        ]
    )
    dates = load_collection_dates(raw, {"Missouri Valley": "MOValley"})
    assert dates["location"].tolist() == ["MOValley", "MOValley"]
    assert set(dates["modality"]) == {"uav", "pleiades"}

    gt = pd.DataFrame(
        {"location": ["MOValley", "MOValley"], "plantingDate": pd.to_datetime(["2022-04-29", None])}
    )
    out = add_days_after_planting(dates, gt)
    uav = out[out["modality"] == "uav"].iloc[0]
    assert uav["dap_min"] == uav["dap_max"] == 75  # 2022-04-29 -> 2022-07-13


def test_collection_dates_separate_image_and_time_columns():
    # Layout of the real DateofCollection.xlsx: modality and TP in separate columns.
    buf = io.BytesIO()
    pd.DataFrame(
        [["Ames", "2022-07-12", "UAV", "TP1"], ["Ames", "2022-09-24", "Satellite", "TP6"]],
        columns=["Location", "Date", "Image", "time"],
    ).to_excel(buf, index=False)
    dates = load_collection_dates(buf.getvalue())
    pairs = list(zip(dates["modality"], dates["timepoint"], strict=True))
    assert pairs == [("pleiades", 6), ("uav", 1)]


def test_load_ground_truth_adds_normalized_experiment():
    csv = (
        b"location,experiment,range,row,plantingDate,yieldPerAcre\n"
        b"MOValley,Hyrbrids,1,2,2022-04-29,150\n"
    )
    gt = load_ground_truth(csv, ALIASES)
    assert gt.loc[0, "experiment_norm"] == "hybrids"
    assert gt.loc[0, "experiment"] == "Hyrbrids"  # source preserved
    assert pd.api.types.is_datetime64_any_dtype(gt["plantingDate"])
