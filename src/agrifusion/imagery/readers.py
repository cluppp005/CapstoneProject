"""Decode plot images from bytes and build valid-pixel masks (zero padding = missing)."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np


@dataclass
class PlotImage:
    """Pixels as (bands, height, width), a boolean valid-pixel mask and band names."""

    data: np.ndarray
    valid: np.ndarray
    bands: list[str]

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.mean()) if self.valid.size else 0.0

    def band(self, name: str) -> np.ndarray:
        return self.data[self.bands.index(name)]


def read_uav(data: bytes) -> PlotImage:
    """Read a UAV PNG (RGB or RGBA). Valid = alpha > 0 if there is alpha, else any RGB > 0."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im)
        mode = im.mode
    if mode not in {"RGB", "RGBA"}:
        raise ValueError(f"Unexpected UAV image mode {mode!r}")
    rgb = np.moveaxis(arr[..., :3], -1, 0)
    valid = arr[..., 3] > 0 if mode == "RGBA" else (rgb > 0).any(axis=0)
    return PlotImage(data=rgb, valid=valid, bands=["R", "G", "B"])


def uav_alpha_disagreement(data: bytes) -> float | None:
    """Fraction of pixels where alpha == 0 and 'all RGB == 0' disagree (None if no alpha)."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        if im.mode != "RGBA":
            return None
        arr = np.asarray(im)
    return float(((arr[..., 3] == 0) != (arr[..., :3] == 0).all(axis=-1)).mean())


def read_pleiades(data: bytes, bands: list[str], nodata: float = 0) -> PlotImage:
    """Read a Pleiades Neo GeoTIFF. `bands` is the band order from the dataset config.

    Valid = at least one band differs from nodata.
    """
    import rasterio

    with rasterio.MemoryFile(data) as mf, mf.open() as r:
        arr = r.read()
    if arr.shape[0] != len(bands):
        raise ValueError(f"Expected {len(bands)} bands, file has {arr.shape[0]}")
    valid = (arr != nodata).any(axis=0)
    return PlotImage(data=arr, valid=valid, bands=list(bands))
