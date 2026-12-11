"""QC sample selection and display stretching."""

import numpy as np
import pandas as pd
import pytest

from agrifusion.imagery.preview import (
    PADDING_COLOR,
    band_means,
    plot_figure,
    select_qc_plots,
    stretch_limits,
    to_display,
)
from agrifusion.imagery.readers import PlotImage


def _plots():
    rows = []
    for loc, n in [("A", 20), ("B", 3)]:
        for i in range(n):
            rows.append(
                {
                    "plot_id": f"{loc}-x-{i}-1",
                    "location": loc,
                    "yieldPerAcre": float(i),
                    "model_ready": True,
                }
            )
    rows.append(
        {"plot_id": "A-x-99-1", "location": "A", "yieldPerAcre": 999.0, "model_ready": False}
    )
    return pd.DataFrame(rows)


def test_select_qc_plots_spreads_yield_and_is_deterministic():
    picked = select_qc_plots(_plots(), 5)
    a = picked[picked["location"] == "A"]
    assert len(a) == 5
    assert a["yieldPerAcre"].is_monotonic_increasing
    assert a["yieldPerAcre"].iloc[0] <= 2 and a["yieldPerAcre"].iloc[-1] >= 17
    assert "A-x-99-1" not in set(picked["plot_id"])  # not model-ready
    assert (picked["location"] == "B").sum() == 3  # fewer plots than requested
    pd.testing.assert_frame_equal(picked, select_qc_plots(_plots(), 5))


def _img(values: dict[str, float], invalid_corner: bool = True) -> PlotImage:
    data = np.stack([np.full((2, 2), v, dtype=float) for v in values.values()])
    valid = np.ones((2, 2), dtype=bool)
    if invalid_corner:
        data[:, 0, 0] = 0
        valid[0, 0] = False
    return PlotImage(data=data, valid=valid, bands=list(values))


def test_stretch_ignores_padding_and_can_link_bands():
    im = _img({"R": 100, "G": 300})
    per_band = stretch_limits([im], ["R", "G"])
    assert per_band["R"][0] == pytest.approx(100)  # padding zeros excluded
    linked = stretch_limits([im], ["R", "G"], linked=True)
    assert linked["R"] == linked["G"]


def test_to_display_paints_padding():
    im = _img({"R": 100, "G": 300, "B": 200})
    rgb = to_display(im, ["R", "G", "B"], stretch_limits([im], ["R", "G", "B"], linked=True))
    assert rgb.shape == (2, 2, 3)
    assert tuple(rgb[0, 0]) == PADDING_COLOR
    assert rgb[1, 1, 1] > rgb[1, 1, 0]  # green brighter than red after linked stretch


def test_band_means_use_valid_pixels_only():
    assert band_means(_img({"NIR": 40, "Red": 10})) == {"NIR": 40.0, "Red": 10.0}


def test_plot_figure_builds():
    import matplotlib.pyplot as plt

    uav = [("t1", _img({"R": 1, "G": 2, "B": 3}))]
    sat = [("t1", _img({"Red": 1, "Green": 2, "Blue": 3, "NIR": 9}))] * 2
    fig = plot_figure("x", uav, sat, ["Red", "Green", "Blue"], ["NIR", "Red", "Green"])
    assert len(fig.axes) == 6
    plt.close(fig)
