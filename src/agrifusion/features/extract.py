"""Turn one plot image into one row of features (valid pixels only)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from agrifusion.features.indices import PLEIADES_INDICES, savi
from agrifusion.features.stats import masked_stats
from agrifusion.imagery.readers import PlotImage

PAPER_SUM_PREFIX = "paper_sum_"


def feature_name(*parts: str) -> str:
    """'RedEdge', 'mean' -> 'rededge_mean'."""
    return "_".join(p.lower() for p in parts)


def mask_qc(image: PlotImage) -> dict:
    n_valid = int(image.valid.sum())
    return {
        "n_pixels": int(image.valid.size),
        "n_valid_pixels": n_valid,
        "valid_pixel_fraction": image.valid_fraction,
        "padding_fraction": 1.0 - image.valid_fraction,
    }


def pleiades_features(
    image: PlotImage,
    *,
    reflectance_scale: float,
    band_stats: Sequence[str],
    indices: Sequence[str],
    min_valid_fraction: float,
    soil_l: float = 0.5,
    paper_sums: bool = True,
) -> dict:
    """Band statistics (as reflectance), index statistics and mask QC for one Pleiades image.

    Images below `min_valid_fraction` keep their QC columns but get NaN features and
    `low_valid = True`. `n_above_scale` counts valid pixel values above the reflectance scale
    (reflectance > 1) for the scale check. Per-band sums go in a separate `paper_sum_` group:
    they grow with plot size, so across sites they mostly encode the site.
    """
    out = mask_qc(image)
    refl = image.data.astype(float) / reflectance_scale
    valid = image.valid
    out["n_above_scale"] = int((image.data[:, valid] > reflectance_scale).sum())
    out["low_valid"] = out["valid_pixel_fraction"] < min_valid_fraction
    use = valid if not out["low_valid"] else np.zeros_like(valid)

    for i, band in enumerate(image.bands):
        for stat, value in masked_stats(refl[i], use, band_stats).items():
            out[feature_name(band, stat)] = value

    lookup = {b: refl[i] for i, b in enumerate(image.bands)}
    for name in indices:
        key = name.lower()
        func, needed = PLEIADES_INDICES[key]
        values = (
            savi(*(lookup[b] for b in needed), soil_l=soil_l)
            if key == "savi"
            else func(*(lookup[b] for b in needed))
        )
        for stat, value in masked_stats(values, use, band_stats).items():
            out[feature_name(key, stat)] = value

    if paper_sums:
        for i, band in enumerate(image.bands):
            out[PAPER_SUM_PREFIX + band.lower()] = masked_stats(refl[i], use, ["sum"])["sum"]
    return out
