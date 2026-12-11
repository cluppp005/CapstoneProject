"""Visual QC: pick sample plots, stretch images for display and draw UAV/Pleiades panels."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from agrifusion.imagery.readers import PlotImage

PADDING_COLOR = (0.85, 0.85, 0.85)  # light grey: clearly not soil or canopy


def select_qc_plots(
    plots: pd.DataFrame, per_location: int, target: str = "yieldPerAcre"
) -> pd.DataFrame:
    """Pick `per_location` model-ready plots per location, spread from low to high yield.

    Deterministic: plots at evenly spaced yield quantiles, so the montage shows the yield range.
    """
    ready = plots[plots["model_ready"]]
    picks = []
    for _, g in ready.groupby("location", sort=True):
        g = g.sort_values([target, "plot_id"]).reset_index(drop=True)
        n = min(per_location, len(g))
        pos = np.unique(np.round(np.linspace(0.05, 0.95, n) * (len(g) - 1)).astype(int))
        picks.append(g.iloc[pos])
    return pd.concat(picks, ignore_index=True) if picks else ready.head(0)


def _limits(vals: np.ndarray, pct: tuple[float, float]) -> tuple[float, float]:
    if vals.size == 0:
        return (0.0, 1.0)
    lo, hi = np.percentile(vals.astype(float), pct)
    return (float(lo), float(hi) if hi > lo else float(lo) + 1.0)


def stretch_limits(
    images: Sequence[PlotImage],
    bands: Sequence[str],
    pct: tuple[float, float] = (2, 98),
    linked: bool = False,
) -> dict[str, tuple[float, float]]:
    """Percentile limits over the valid pixels of all images (shared across dates).

    `linked=True` gives every band the same limits, which keeps true-colour balance; per-band
    limits (the default) suit false-colour composites.
    """
    vals = {b: np.concatenate([im.band(b)[im.valid].ravel() for im in images]) for b in bands}
    if linked:
        shared = _limits(np.concatenate(list(vals.values())), pct)
        return {b: shared for b in bands}
    return {b: _limits(v, pct) for b, v in vals.items()}


def to_display(
    image: PlotImage, bands: Sequence[str], limits: dict[str, tuple[float, float]]
) -> np.ndarray:
    """Compose a (height, width, 3) float image in [0, 1]; padding is drawn light grey."""
    rgb = np.stack(
        [
            np.clip(
                (image.band(b).astype(float) - limits[b][0]) / (limits[b][1] - limits[b][0]), 0, 1
            )
            for b in bands
        ],
        axis=-1,
    )
    rgb[~image.valid] = PADDING_COLOR
    return rgb


def band_means(image: PlotImage) -> dict[str, float]:
    """Mean of each band over valid pixels (NaN if none are valid)."""
    return {
        b: float(image.band(b)[image.valid].mean()) if image.valid.any() else float("nan")
        for b in image.bands
    }


def plot_figure(
    title: str,
    uav: Sequence[tuple[str, PlotImage]],
    pleiades: Sequence[tuple[str, PlotImage]],
    true_color: Sequence[str],
    false_color: Sequence[str],
):
    """Three rows: UAV RGB, Pleiades true colour, Pleiades false colour (NIR, Red, Green).

    Each entry is (panel title, image), already in date order. Stretch limits are shared within
    a row, so brightness changes between dates are real, not display artefacts. True-colour rows
    use one stretch for all bands so colour balance is preserved.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = max(len(uav), len(pleiades), 1)
    fig, axes = plt.subplots(3, ncols, figsize=(1.7 * ncols, 9), squeeze=False)
    rows = [
        ("UAV RGB", uav, ["R", "G", "B"], True),
        ("Pléiades true colour", pleiades, list(true_color), True),
        ("Pléiades false colour\n(NIR, Red, Green)", pleiades, list(false_color), False),
    ]
    for r, (label, panels, bands, linked) in enumerate(rows):
        limits = stretch_limits([im for _, im in panels], bands, linked=linked) if panels else {}
        for c in range(ncols):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(panels):
                ax.set_axis_off()
                continue
            name, im = panels[c]
            ax.imshow(to_display(im, bands, limits), interpolation="nearest")
            ax.set_title(f"{name}\nvalid {im.valid_fraction:.0%}", fontsize=8)
        axes[r, 0].set_ylabel(label, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
