"""Feature extraction uses valid pixels only and is unaffected by padding."""

import numpy as np
import pytest

from agrifusion.features.extract import (
    PAPER_SUM_PREFIX,
    feature_name,
    mean_abs_gradient,
    pleiades_features,
    uav_features,
)
from agrifusion.features.stats import masked_stats
from agrifusion.imagery.readers import PlotImage

BANDS = ["Red", "Green", "Blue", "NIR", "RedEdge", "DeepBlue"]
CANOPY = np.array([500, 800, 400, 4000, 2000, 450], dtype=np.uint16)  # reflectance x 10,000
KW = dict(
    reflectance_scale=10000,
    band_stats=["mean", "median", "std", "p10", "p90"],
    indices=["NDVI", "NDRE", "GNDVI", "SAVI", "GLI", "NGRDI"],
    min_valid_fraction=0.5,
    paper_sum_layers=["red", "green", "blue", "nir", "rededge", "deepblue", "ndvi", "savi"],
)


def _image(h=6, w=4, pad=0, values=CANOPY):
    data = np.zeros((6, h + 2 * pad, w + 2 * pad), dtype=np.uint16)
    data[:, pad : pad + h, pad : pad + w] = values[:, None, None]
    return PlotImage(data=data, valid=(data != 0).any(axis=0), bands=BANDS)


def test_masked_stats_ignore_invalid_and_nan():
    v = np.array([1.0, 2.0, 3.0, np.nan, 100.0])
    valid = np.array([True, True, True, True, False])
    s = masked_stats(v, valid, ["mean", "median", "sum"])
    assert s == {"mean": 2.0, "median": 2.0, "sum": 6.0}


def test_masked_stats_empty_and_unknown():
    s = masked_stats(np.zeros(3), np.zeros(3, bool), ["mean", "p90"])
    assert all(np.isnan(x) for x in s.values())
    with pytest.raises(ValueError):
        masked_stats(np.zeros(3), np.ones(3, bool), ["mode"])


def test_feature_values_on_uniform_canopy():
    f = pleiades_features(_image(), **KW)
    assert f["nir_mean"] == pytest.approx(0.40)
    assert f["red_median"] == pytest.approx(0.05)
    assert f["ndvi_mean"] == pytest.approx(0.35 / 0.45)
    assert f["savi_mean"] == pytest.approx(1.5 * 0.35 / 0.95)
    assert f["ndvi_std"] == pytest.approx(0.0)
    assert f["n_above_scale"] == 0 and not f["low_valid"]
    assert len([k for k in f if k.startswith(PAPER_SUM_PREFIX)]) == 8
    assert f[PAPER_SUM_PREFIX + "ndvi"] == pytest.approx(24 * 0.35 / 0.45)


def test_padding_changes_qc_but_not_features():
    plain = pleiades_features(_image(), **KW)
    padded = pleiades_features(_image(pad=1), **KW)
    assert padded["padding_fraction"] > 0 == plain["padding_fraction"]
    assert padded["n_valid_pixels"] == plain["n_valid_pixels"] == 24
    for k, v in plain.items():
        if k in {"n_pixels", "valid_pixel_fraction", "padding_fraction"}:
            continue
        assert padded[k] == pytest.approx(v), k


def test_sums_grow_with_plot_size_means_do_not():
    small = pleiades_features(_image(h=6), **KW)
    large = pleiades_features(_image(h=12), **KW)
    assert large["nir_mean"] == pytest.approx(small["nir_mean"])
    assert large[PAPER_SUM_PREFIX + "nir"] == pytest.approx(2 * small[PAPER_SUM_PREFIX + "nir"])


def test_low_valid_image_gets_nan_features_and_flag():
    img = _image(h=2, w=2, pad=2)  # 4 valid of 36 pixels
    f = pleiades_features(img, **KW)
    assert f["low_valid"]
    assert f["valid_pixel_fraction"] == pytest.approx(4 / 36)
    assert np.isnan(f["ndvi_mean"]) and np.isnan(f["nir_mean"])


def test_values_above_scale_are_counted():
    f = pleiades_features(_image(values=CANOPY.copy() * 3), **KW)  # NIR 12,000 > 10,000
    assert f["n_above_scale"] == 24


def test_features_finite_on_valid_pixels():
    f = pleiades_features(_image(pad=1), **KW)  # exactly 50% valid: at the threshold, kept
    assert not f["low_valid"]
    feats = [v for k, v in f.items() if isinstance(v, float) and k != "padding_fraction"]
    assert all(np.isfinite(feats))


def test_feature_name():
    assert feature_name("RedEdge", "mean") == "rededge_mean"


def test_masked_stats_percentiles_match_numpy():
    rng = np.random.default_rng(1)
    v = rng.normal(size=101)
    s = masked_stats(v, np.ones(101, bool), ["median", "p10", "p90", "std"])
    assert s["median"] == pytest.approx(np.median(v))
    assert s["p10"] == pytest.approx(np.percentile(v, 10))
    assert s["std"] == pytest.approx(np.std(v))


# ---- UAV -----------------------------------------------------------------------------------
UAV_KW = dict(
    rgb_stats=["mean", "median", "std", "p10", "p90"],
    indices=["GLI", "NGRDI", "ExG", "VARI"],
    min_valid_fraction=0.5,
    paper_sum_layers=["red", "green", "blue", "gli", "ngrdi"],
)
LEAF = (60, 140, 50)  # green canopy, 0-255
SOIL = (150, 120, 90)  # brown soil


def _uav(pixels, pad=0):
    """pixels: (h, w, 3) uint8; padding is a zero frame."""
    h, w, _ = pixels.shape
    data = np.zeros((3, h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    data[:, pad : pad + h, pad : pad + w] = np.moveaxis(pixels, -1, 0)
    return PlotImage(data=data, valid=(data > 0).any(axis=0), bands=["R", "G", "B"])


def _fill(color, h=4, w=6):
    return np.broadcast_to(np.array(color, dtype=np.uint8), (h, w, 3)).copy()


def test_uav_values_on_uniform_leaf():
    f = uav_features(_uav(_fill(LEAF)), **UAV_KW)
    assert f["green_mean"] == pytest.approx(140 / 255)
    assert f["gli_mean"] == pytest.approx((280 - 60 - 50) / (280 + 60 + 50))
    assert f["green_cover"] == 1.0
    assert f["exg_gradient"] == pytest.approx(0.0)
    assert f["saturated_fraction"] == 0.0
    assert len([k for k in f if k.startswith(PAPER_SUM_PREFIX)]) == 5


def test_green_cover_counts_leaf_share():
    px = _fill(SOIL)
    px[:, :3] = LEAF  # left half leaf
    f = uav_features(_uav(px), **UAV_KW)
    assert f["green_cover"] == pytest.approx(0.5)
    assert f["exg_gradient"] > 0  # a leaf/soil edge


def test_uav_padding_changes_qc_but_not_features():
    px = _fill(SOIL)
    px[:, :3] = LEAF
    plain = uav_features(_uav(px), **UAV_KW)
    padded = uav_features(_uav(px, pad=1), **UAV_KW)
    assert padded["padding_fraction"] > 0
    for k, v in plain.items():
        if k in {"n_pixels", "valid_pixel_fraction", "padding_fraction"}:
            continue
        assert padded[k] == pytest.approx(v), k


def test_uav_saturation_and_low_valid():
    px = _fill(LEAF)
    px[0, 0] = (255, 255, 255)
    f = uav_features(_uav(px), **UAV_KW)
    assert f["saturated_fraction"] == pytest.approx(1 / 24)
    low = uav_features(_uav(_fill(LEAF, 1, 1), pad=2), **UAV_KW)
    assert low["low_valid"] and np.isnan(low["green_cover"]) and np.isnan(low["gli_mean"])


def test_mean_abs_gradient_skips_invalid_neighbours():
    v = np.array([[0.0, 1.0, 5.0]])
    assert mean_abs_gradient(v, np.array([[True, True, False]])) == pytest.approx(1.0)
    assert np.isnan(mean_abs_gradient(v, np.zeros((1, 3), bool)))
