"""Plot ID/filename parsing is deterministic; TP labels resolve to actual dates."""

import io

import numpy as np
import pandas as pd
import pytest

from agrifusion.data.archive import parse_member
from agrifusion.data.manifest import (
    attach_dates,
    image_table,
    make_plot_id,
    missing_image_report,
    plots_table,
    read_image_header,
)

ROOT = "DataPublication_final"
ALIASES = {"hyrbrids": "hybrids"}


def _members(paths):
    return [parse_member(f"{ROOT}/{p}", 100) for p in paths]


def _dates():
    return pd.DataFrame(
        {
            "location": ["Ames", "Ames", "MOValley", "MOValley", "MOValley"],
            "modality": ["uav", "pleiades", "uav", "pleiades", "pleiades"],
            "timepoint": [1, 1, 1, 1, 2],
            "acquisition_date": pd.to_datetime(
                ["2022-07-12", "2022-07-15", "2022-07-13", "2022-07-13", "2022-07-21"]
            ),
        }
    )


def _gt():
    return pd.DataFrame(
        {
            "location": ["Ames", "Ames", "MOValley", "MOValley"],
            "experiment": ["4231", "4233", "Hyrbrids", None],
            "experiment_norm": ["4231", "4233", "hybrids", None],
            "range": [10, 10, 29, 5],
            "row": [2, 2, 7, 30],
            "plantingDate": pd.to_datetime(["2022-05-22", "2022-05-23", "2022-04-29", None]),
            "yieldPerAcre": [150.0, 120.0, np.nan, np.nan],
        }
    )


IMAGES = [
    "UAV/Ames/TP1/Ames-TP1-4231_10_2.PNG",
    "Satellite/Ames/TP1/Ames-TP1-4231_10_2.TIF",
    "UAV/Ames/TP1/Ames-TP1-4233_10_2.PNG",
    "Satellite/Ames/TP1/Ames-TP1-4233_10_2.TIF",
    "UAV/MOValley/TP1/MOValley-TP1-Hybrids_29_7.PNG",
    "Satellite/MOValley/TP1/MOValley-TP1-Hybrids_29_7.TIF",
    "Satellite/MOValley/TP2/MOValley-TP2-Hybrids_29_7.TIF",
    "UAV/MOValley/TP1/MOValley-TP1-Hybrids_30_5.PNG",  # no label row; GT has (5, 30)
    "Satellite/FieldLevelImages/Ames-TP1-4231.PNG",  # not a plot image
]


def test_plot_id_is_deterministic_and_typed():
    assert make_plot_id("Ames", "4231", 10, 2) == "Ames-4231-10-2"
    assert make_plot_id("Ames", "4231", np.int64(10), 2.0) == "Ames-4231-10-2"


@pytest.mark.parametrize("bad", [("Ames", None, 1, 1), ("Ames", "a-b", 1, 1)])
def test_plot_id_rejects_incomplete_or_ambiguous_keys(bad):
    with pytest.raises(ValueError):
        make_plot_id(*bad)


def test_experiment_disambiguates_same_range_row():
    imgs = image_table(_members(IMAGES), ALIASES)
    ames = imgs[imgs["location"] == "Ames"]
    assert sorted(ames["plot_id"].unique()) == ["Ames-4231-10-2", "Ames-4233-10-2"]


def test_image_table_normalizes_experiment_and_drops_field_level():
    imgs = image_table(_members(IMAGES), ALIASES)
    assert len(imgs) == 8
    mo = imgs[imgs["plot_id"] == "MOValley-hybrids-29-7"]
    assert set(mo["experiment"]) == {"Hybrids"}  # source kept
    assert len(mo) == 3


def test_image_table_rejects_duplicate_images():
    dup = ["UAV/Ames/TP1/Ames-TP1-4231_10_2.PNG", "UAV/Ames/TP1/Ames-TP1-4231_10_2.png"]
    with pytest.raises(ValueError, match="Duplicate"):
        image_table(_members(dup), ALIASES)


def test_timepoints_resolve_to_actual_dates_and_plot_dap():
    m = attach_dates(image_table(_members(IMAGES), ALIASES), _dates(), _gt())
    row = m.query("plot_id == 'Ames-4233-10-2' and modality == 'uav'").iloc[0]
    assert row["acquisition_date"] == pd.Timestamp("2022-07-12")
    # Ames 4233 was planted a day later than 4231: DAP uses the plot's own planting date.
    assert row["days_after_planting"] == 50
    other = m.query("plot_id == 'Ames-4231-10-2' and modality == 'uav'").iloc[0]
    assert other["days_after_planting"] == 51
    # Same TP number, different modality -> different date.
    sat = m.query("plot_id == 'Ames-4233-10-2' and modality == 'pleiades'").iloc[0]
    assert sat["acquisition_date"] == pd.Timestamp("2022-07-15")
    # Unlabelled plot: date known, DAP unknown.
    orphan = m.query("plot_id == 'MOValley-hybrids-30-5'").iloc[0]
    assert pd.isna(orphan["days_after_planting"])


def test_attach_dates_fails_on_undated_images():
    dates = _dates().query("not (location == 'MOValley' and timepoint == 2)")
    with pytest.raises(ValueError, match="acquisition date"):
        attach_dates(image_table(_members(IMAGES), ALIASES), dates, _gt())


def test_plots_table_and_missing_report():
    gt = _gt()
    m = attach_dates(image_table(_members(IMAGES), ALIASES), _dates(), gt)
    plots = plots_table(gt, m, "yieldPerAcre").set_index("plot_id")
    assert len(plots) == 3  # row without experiment cannot be keyed
    assert plots.loc["MOValley-hybrids-29-7", "all_timepoints_both_modalities"]
    assert not plots.loc["MOValley-hybrids-29-7", "model_ready"]  # no yield
    # Ames plots have 1 Pleiades TP but the expected count is 2 (from the manifest).
    assert not plots.loc["Ames-4231-10-2", "model_ready"]

    report = missing_image_report(gt, m, _dates(), "yieldPerAcre")
    assert (report["issue"] == "label_row_without_image").sum() == 0
    orphans = report[report["issue"] == "image_without_label_row"]
    assert orphans["plot_id"].tolist() == ["MOValley-hybrids-30-5"]
    assert orphans["detail"].tolist() == ["blank_experiment_row_swapped_range_row"]


def test_missing_report_lists_absent_timepoints():
    gt = _gt()
    imgs = [p for p in IMAGES if "TP2" not in p]
    m = attach_dates(image_table(_members(imgs), ALIASES), _dates(), gt)
    report = missing_image_report(gt, m, _dates(), "yieldPerAcre")
    missing = report[report["issue"] == "label_row_without_image"]
    assert missing[["plot_id", "modality", "timepoint"]].values.tolist() == [
        ["MOValley-hybrids-29-7", "pleiades", 2]
    ]
    assert missing["detail"].tolist() == ["no_yield"]


def test_read_png_header():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGBA", (7, 5)).save(buf, format="PNG")
    h = read_image_header(buf.getvalue(), "png")
    assert (h["width"], h["height"], h["band_count"], h["dtype"]) == (7, 5, 4, "uint8")
    assert h["band_descriptions"] == "R|G|B|A"


def test_read_tif_header():
    import rasterio
    from rasterio.transform import from_origin

    data = np.zeros((6, 4, 3), dtype="uint16")
    with rasterio.MemoryFile() as mf:
        with mf.open(
            driver="GTiff",
            width=3,
            height=4,
            count=6,
            dtype="uint16",
            crs="EPSG:32615",
            transform=from_origin(439390.8, 4651696.2, 0.3, 0.3),
            nodata=0,
        ) as dst:
            dst.write(data)
            dst.set_band_description(1, "Red")
        raw = mf.read()
    h = read_image_header(raw, "TIF")
    assert (h["width"], h["height"], h["band_count"], h["dtype"]) == (3, 4, 6, "uint16")
    assert h["crs"] == "EPSG:32615" and h["pixel_size"] == pytest.approx(0.3)
    assert h["band_descriptions"].startswith("Red|")
