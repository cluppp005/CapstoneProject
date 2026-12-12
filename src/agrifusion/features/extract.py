"""Turn one plot image into one row of features (valid pixels only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from agrifusion.features.indices import PLEIADES_INDICES, UAV_INDICES, exgr, savi
from agrifusion.features.stats import masked_stats
from agrifusion.imagery.readers import PlotImage

PAPER_SUM_PREFIX = "paper_sum_"
UAV_CHANNELS = {"R": "red", "G": "green", "B": "blue"}


def feature_name(*parts: str) -> str:
    """'RedEdge', 'mean' -> 'rededge_mean'."""
    return "_".join(p.lower() for p in parts)


def mask_qc(image: PlotImage, min_valid_fraction: float) -> dict:
    return {
        "n_pixels": int(image.valid.size),
        "n_valid_pixels": int(image.valid.sum()),
        "valid_pixel_fraction": image.valid_fraction,
        "padding_fraction": 1.0 - image.valid_fraction,
        "low_valid": image.valid_fraction < min_valid_fraction,
    }


def layer_features(
    layers: Mapping[str, np.ndarray],
    use: np.ndarray,
    stats: Sequence[str],
    paper_sum_layers: Sequence[str] = (),
) -> dict:
    """`<layer>_<stat>` for every layer, plus `paper_sum_<layer>` for the listed layers.

    Sums sit in their own group: they grow with plot size, so across sites they mostly encode
    the site. They exist only to replicate the within-site setup of Shrestha et al. (2025).
    """
    out = {}
    for name, values in layers.items():
        for stat, value in masked_stats(values, use, stats).items():
            out[feature_name(name, stat)] = value
    for name in paper_sum_layers:
        out[PAPER_SUM_PREFIX + name.lower()] = masked_stats(layers[name.lower()], use, ["sum"])[
            "sum"
        ]
    return out


def mean_abs_gradient(values: np.ndarray, valid: np.ndarray) -> float:
    """Mean absolute difference between valid, finite horizontal and vertical neighbours.

    A simple texture measure: high when greenness changes sharply (rows, gaps, soil patches).
    It depends on pixel size, which differs between UAV flights.
    """
    ok = valid & np.isfinite(values)
    diffs = [
        np.abs(np.diff(values, axis=axis))[ok_pair]
        for axis, ok_pair in (
            (1, ok[:, 1:] & ok[:, :-1]),
            (0, ok[1:, :] & ok[:-1, :]),
        )
    ]
    d = np.concatenate(diffs)
    return float(d.mean()) if d.size else float("nan")


def green_mask(image: PlotImage) -> np.ndarray:
    """Valid UAV pixels classified as green vegetation (ExG - ExR > 0)."""
    rgb = [image.band(c).astype(float) / 255 for c in UAV_CHANNELS]
    veg = exgr(*rgb)
    return image.valid & np.isfinite(veg) & (veg > 0)


def pleiades_features(
    image: PlotImage,
    *,
    reflectance_scale: float,
    band_stats: Sequence[str],
    indices: Sequence[str],
    min_valid_fraction: float,
    soil_l: float = 0.5,
    paper_sum_layers: Sequence[str] = (),
) -> dict:
    """Band statistics (as reflectance), index statistics and mask QC for one Pleiades image.

    Images below `min_valid_fraction` keep their QC columns but get NaN features and
    `low_valid = True`. `n_above_scale` counts valid pixel values above the reflectance scale
    (reflectance > 1) for the scale check.
    """
    out = mask_qc(image, min_valid_fraction)
    out["n_above_scale"] = int((image.data[:, image.valid] > reflectance_scale).sum())
    use = image.valid if not out["low_valid"] else np.zeros_like(image.valid)

    refl = image.data.astype(float) / reflectance_scale
    bands = {b: refl[i] for i, b in enumerate(image.bands)}
    layers = {b.lower(): v for b, v in bands.items()}
    for name in indices:
        key = name.lower()
        func, needed = PLEIADES_INDICES[key]
        args = [bands[b] for b in needed]
        layers[key] = savi(*args, soil_l=soil_l) if key == "savi" else func(*args)
    out.update(layer_features(layers, use, band_stats, paper_sum_layers))
    return out


def uav_features(
    image: PlotImage,
    *,
    rgb_stats: Sequence[str],
    indices: Sequence[str],
    min_valid_fraction: float,
    paper_sum_layers: Sequence[str] = (),
) -> dict:
    """RGB statistics (scaled to 0-1), colour-index statistics, green cover and texture.

    - `green_cover`: share of valid pixels with ExG - ExR > 0 (crop and weeds alike).
    - `exg_gradient`: mean absolute neighbour difference of ExG (texture).
    - `saturated_fraction`: share of valid pixels with any channel at 255 (QC).
    """
    out = mask_qc(image, min_valid_fraction)
    valid = image.valid
    out["saturated_fraction"] = (
        float((image.data[:, valid] == 255).any(axis=0).mean()) if valid.any() else float("nan")
    )
    use = valid if not out["low_valid"] else np.zeros_like(valid)

    rgb = {c: image.band(c).astype(float) / 255 for c in UAV_CHANNELS}
    layers = {UAV_CHANNELS[c]: v for c, v in rgb.items()}
    for name in indices:
        key = name.lower()
        func, needed = UAV_INDICES[key]
        layers[key] = func(*(rgb[c] for c in needed))
    out.update(layer_features(layers, use, rgb_stats, paper_sum_layers))

    defined = use & np.isfinite(exgr(rgb["R"], rgb["G"], rgb["B"]))
    out["green_cover"] = float(green_mask(image)[defined].mean()) if defined.any() else float("nan")
    exg_layer = layers["exg"] if "exg" in layers else UAV_INDICES["exg"][0](*rgb.values())
    out["exg_gradient"] = mean_abs_gradient(exg_layer, use)
    return out
