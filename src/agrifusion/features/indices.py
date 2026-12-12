"""Per-pixel vegetation indices. Inputs are float arrays; a zero denominator gives NaN.

Satellite indices expect reflectance (0-1). Ratio indices do not depend on a common scale factor,
but SAVI does, because its soil term L is defined in reflectance units.
"""

from __future__ import annotations

import numpy as np


def safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with NaN where den == 0 (no division warnings)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return safe_ratio(a - b, a + b)


def ndvi(nir, red):
    return normalized_difference(nir, red)


def ndre(nir, red_edge):
    return normalized_difference(nir, red_edge)


def gndvi(nir, green):
    return normalized_difference(nir, green)


def ngrdi(green, red):
    return normalized_difference(green, red)


def savi(nir, red, soil_l: float = 0.5):
    """Soil-adjusted vegetation index (Huete 1988). Inputs must be reflectance."""
    nir = np.asarray(nir, dtype=float)
    red = np.asarray(red, dtype=float)
    return safe_ratio((1 + soil_l) * (nir - red), nir + red + soil_l)


def gli(red, green, blue):
    """Green leaf index: (2G - R - B) / (2G + R + B)."""
    red, green, blue = (np.asarray(x, dtype=float) for x in (red, green, blue))
    return safe_ratio(2 * green - red - blue, 2 * green + red + blue)


def exg(red, green, blue):
    """Excess green on chromatic coordinates: 2g - r - b, with r = R / (R + G + B)."""
    red, green, blue = (np.asarray(x, dtype=float) for x in (red, green, blue))
    total = red + green + blue
    return 2 * safe_ratio(green, total) - safe_ratio(red, total) - safe_ratio(blue, total)


def vari(red, green, blue, clip: float | None = 1.0):
    """Visible atmospherically resistant index: (G - R) / (G + R - B).

    The denominator approaches zero on dark pixels, where VARI explodes (|VARI| up to 11 in this
    dataset). Per-pixel values are clipped to [-clip, clip] unless `clip` is None.
    """
    red, green, blue = (np.asarray(x, dtype=float) for x in (red, green, blue))
    out = safe_ratio(green - red, green + red - blue)
    return out if clip is None else np.clip(out, -clip, clip)


def exgr(red, green, blue):
    """Excess green minus excess red (Meyer & Neto 2008) on chromatic coordinates.

    ExG - ExR = (2g - r - b) - (1.4r - g). Pixels with ExGR > 0 are classified as green
    vegetation, with no threshold to tune.
    """
    red, green, blue = (np.asarray(x, dtype=float) for x in (red, green, blue))
    total = red + green + blue
    r, g, b = (safe_ratio(x, total) for x in (red, green, blue))
    return (2 * g - r - b) - (1.4 * r - g)


# Satellite indices: name -> (function, band names it takes, in order).
PLEIADES_INDICES = {
    "ndvi": (ndvi, ["NIR", "Red"]),
    "ndre": (ndre, ["NIR", "RedEdge"]),
    "gndvi": (gndvi, ["NIR", "Green"]),
    "savi": (savi, ["NIR", "Red"]),
    "gli": (gli, ["Red", "Green", "Blue"]),
    "ngrdi": (ngrdi, ["Green", "Red"]),
}

# UAV indices on RGB scaled to 0-1.
UAV_INDICES = {
    "gli": (gli, ["R", "G", "B"]),
    "ngrdi": (ngrdi, ["G", "R"]),
    "exg": (exg, ["R", "G", "B"]),
    "vari": (vari, ["R", "G", "B"]),
}
