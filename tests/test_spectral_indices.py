"""NDVI/NDRE are correct with the verified band order and finite on valid pixels."""

import numpy as np
import pytest

from agrifusion.features.indices import (
    PLEIADES_INDICES,
    exg,
    exgr,
    gli,
    gndvi,
    ndre,
    ndvi,
    ngrdi,
    safe_ratio,
    savi,
    vari,
)

# Typical green canopy reflectance.
NIR, RED, GREEN, BLUE, RE = 0.40, 0.05, 0.08, 0.04, 0.20


def test_ndvi_known_value_and_scale_invariance():
    assert ndvi(NIR, RED) == pytest.approx(0.35 / 0.45)
    assert ndvi(NIR * 10000, RED * 10000) == pytest.approx(ndvi(NIR, RED))


def test_other_normalized_differences():
    assert ndre(NIR, RE) == pytest.approx(0.20 / 0.60)
    assert gndvi(NIR, GREEN) == pytest.approx(0.32 / 0.48)
    assert ngrdi(GREEN, RED) == pytest.approx(0.03 / 0.13)


def test_savi_depends_on_reflectance_scale():
    assert savi(NIR, RED) == pytest.approx(1.5 * 0.35 / 0.95)  # 0.553
    raw = savi(NIR * 10000, RED * 10000)
    assert raw == pytest.approx(1.5 * 3500 / 4500.5)  # soil term vanishes
    assert raw > 1


def test_rgb_indices():
    assert gli(RED, GREEN, BLUE) == pytest.approx((0.16 - 0.09) / (0.16 + 0.09))
    assert gli(0, 1, 0) == pytest.approx(1.0)  # pure green
    total = RED + GREEN + BLUE
    assert exg(RED, GREEN, BLUE) == pytest.approx((2 * GREEN - RED - BLUE) / total)
    assert vari(RED, GREEN, BLUE) == pytest.approx(0.03 / 0.09)


def test_vegetation_beats_soil():
    soil = dict(nir=0.25, red=0.20)
    assert ndvi(NIR, RED) > 0.7 > ndvi(soil["nir"], soil["red"])


def test_zero_denominators_give_nan_without_warnings():
    with np.errstate(all="raise"):
        assert np.isnan(ndvi(0, 0))
        assert np.isnan(gli(0, 0, 0))
        assert np.isnan(exg(0, 0, 0))
        out = safe_ratio(np.array([1.0, 2.0]), np.array([0.0, 4.0]))
    assert np.isnan(out[0]) and out[1] == 0.5


def test_normalized_indices_bounded_for_nonnegative_input():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 1, 1000), rng.uniform(0, 1, 1000)
    for v in (ndvi(a, b), ndre(a, b), gndvi(a, b), ngrdi(a, b)):
        assert np.nanmin(v) >= -1 and np.nanmax(v) <= 1


def test_pleiades_index_table_uses_named_bands():
    bands = {"Red", "Green", "Blue", "NIR", "RedEdge", "DeepBlue"}
    for _, needed in PLEIADES_INDICES.values():
        assert set(needed) <= bands


def test_vari_is_clipped_on_dark_pixels():
    # G - R = 0.01, G + R - B = 0.001: raw VARI = 10
    assert vari(0.010, 0.020, 0.029, clip=None) == pytest.approx(10.0)
    assert vari(0.010, 0.020, 0.029) == pytest.approx(1.0)


def test_exgr_separates_leaf_from_soil():
    assert exgr(60, 140, 50) > 0  # green leaf
    assert exgr(150, 120, 90) < 0  # brown soil
    assert exgr(200, 200, 200) < 0  # grey / white
    assert np.isnan(exgr(0, 0, 0))
