"""Zero padding is excluded by valid-pixel masks; valid-pixel fractions are correct."""

import io

import numpy as np
import pytest

from agrifusion.imagery.readers import read_pleiades, read_uav, uav_alpha_disagreement

BANDS = ["Red", "Green", "Blue", "NIR", "RedEdge", "DeepBlue"]


def _png(arr: np.ndarray, mode: str) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _tif(arr: np.ndarray) -> bytes:
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.MemoryFile() as mf:
        with mf.open(
            driver="GTiff",
            transform=from_origin(0, 0, 0.3, 0.3),
            width=arr.shape[2],
            height=arr.shape[1],
            count=arr.shape[0],
            dtype=arr.dtype,
            nodata=0,
        ) as dst:
            dst.write(arr)
        return mf.read()


def test_uav_rgba_mask_uses_alpha():
    arr = np.full((4, 5, 4), 100, dtype=np.uint8)
    arr[0, :, 3] = 0  # top row transparent
    arr[1, 0, :3] = 0  # black but opaque pixel: real shadow, stays valid
    im = read_uav(_png(arr, "RGBA"))
    assert im.data.shape == (3, 4, 5)
    assert im.valid_fraction == pytest.approx(15 / 20)
    assert im.valid[1, 0]


def test_uav_rgb_mask_uses_zero_padding():
    arr = np.full((4, 5, 3), 80, dtype=np.uint8)
    arr[:, 0] = 0
    im = read_uav(_png(arr, "RGB"))
    assert im.valid_fraction == pytest.approx(16 / 20)
    assert not im.valid[:, 0].any()


def test_alpha_disagreement():
    arr = np.full((2, 2, 4), 50, dtype=np.uint8)
    arr[0, 0] = 0  # transparent and black: agree
    arr[1, 1, 3] = 0  # transparent but coloured: disagree
    assert uav_alpha_disagreement(_png(arr, "RGBA")) == pytest.approx(0.25)
    assert uav_alpha_disagreement(_png(arr[..., :3].copy(), "RGB")) is None


def test_pleiades_mask_and_band_lookup():
    arr = np.zeros((6, 3, 4), dtype=np.uint16)
    arr[:, 1:, 1:] = np.arange(1, 7, dtype=np.uint16)[:, None, None] * 100
    arr[3, 0, 0] = 5  # one band non-zero: pixel counts as valid
    im = read_pleiades(_tif(arr), BANDS)
    assert im.valid.sum() == 6 + 1
    assert im.band("NIR")[1, 1] == 400  # 4th band in file order
    assert im.band("Red")[1, 1] == 100


def test_pleiades_band_count_mismatch():
    arr = np.ones((4, 2, 2), dtype=np.uint16)
    with pytest.raises(ValueError, match="bands"):
        read_pleiades(_tif(arr), BANDS)
