"""Feature sanity checks: seasonal curves, UAV-vs-satellite agreement, within-site correlations.

All checks are descriptive. Nothing here selects features or tunes anything.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

# Reference palette, categorical slots 1-5 in fixed order (dataviz skill, light mode).
SITE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def season_medians(feats: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Median of `columns` per location x acquisition date, over model-ready plots."""
    ready = feats[feats["model_ready"]]
    return (
        ready.groupby(["location", "acquisition_date"])
        .agg(
            dap=("days_after_planting", "median"),
            n=("plot_id", "nunique"),
            **{c: (c, "median") for c in columns},
        )
        .reset_index()
        .sort_values(["location", "dap"])
    )


def nearest_date_pairs(uav: pd.DataFrame, sat: pd.DataFrame, max_gap_days: int) -> pd.DataFrame:
    """For each UAV flight, the satellite acquisition at the same site nearest in time.

    Returns one row per (location, uav date) with the paired satellite date and the gap in days;
    pairs further apart than `max_gap_days` are dropped.
    """
    u = uav[["location", "acquisition_date"]].drop_duplicates()
    s = sat[["location", "acquisition_date"]].drop_duplicates()
    m = u.merge(s, on="location", suffixes=("_uav", "_sat"))
    m["gap_days"] = (m["acquisition_date_sat"] - m["acquisition_date_uav"]).dt.days
    m = m.loc[
        m.groupby(["location", "acquisition_date_uav"])["gap_days"].apply(
            lambda g: g.abs().idxmin()
        )
    ]
    return m[m["gap_days"].abs() <= max_gap_days].reset_index(drop=True)


def paired_values(
    uav: pd.DataFrame, sat: pd.DataFrame, pairs: pd.DataFrame, uav_col: str, sat_col: str
) -> pd.DataFrame:
    """Plot-level UAV and satellite values for each nearest-date pair (model-ready plots)."""
    u = uav[uav["model_ready"]][["plot_id", "location", "acquisition_date", uav_col]].rename(
        columns={"acquisition_date": "acquisition_date_uav", uav_col: "uav_value"}
    )
    s = sat[sat["model_ready"]][["plot_id", "acquisition_date", sat_col]].rename(
        columns={"acquisition_date": "acquisition_date_sat", sat_col: "sat_value"}
    )
    return pairs.merge(u, on=["location", "acquisition_date_uav"]).merge(
        s, on=["plot_id", "acquisition_date_sat"]
    )


def pair_agreement(paired: pd.DataFrame) -> pd.DataFrame:
    """Pearson r between UAV and satellite values per location x date pair."""
    rows = []
    for (loc, du, ds, gap), g in paired.groupby(
        ["location", "acquisition_date_uav", "acquisition_date_sat", "gap_days"]
    ):
        r = g["uav_value"].corr(g["sat_value"]) if len(g) > 2 else np.nan
        rows.append(
            {
                "location": loc,
                "uav_date": du.date(),
                "sat_date": ds.date(),
                "gap_days": int(gap),
                "n_plots": len(g),
                "pearson_r": r,
            }
        )
    return pd.DataFrame(rows)


def within_site_correlations(
    feats: pd.DataFrame, columns: Sequence[str], target: pd.Series
) -> pd.DataFrame:
    """Spearman correlation of each feature with yield, per location x date (descriptive only).

    `target` is indexed by plot_id. Spearman is used so a few extreme plots do not dominate.
    """
    ready = feats[feats["model_ready"]].copy()
    ready["_y"] = ready["plot_id"].map(target)
    rows = []
    for (loc, date), g in ready.groupby(["location", "acquisition_date"]):
        rec = {
            "location": loc,
            "acquisition_date": date.date(),
            "dap": float(g["days_after_planting"].median()),
            "n_plots": len(g),
        }
        for c in columns:
            rec[c] = g[c].corr(g["_y"], method="spearman")
        rows.append(rec)
    return pd.DataFrame(rows)


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)


def plot_season_curves(panels: Sequence[tuple[str, pd.DataFrame, str]], locations: Sequence[str]):
    """Small multiples: one panel per (title, medians table, column); one line per site."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(locations, SITE_COLORS, strict=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), squeeze=False)
    for ax, (title, med, col) in zip(axes[0], panels, strict=True):
        for loc in locations:
            g = med[med["location"] == loc]
            if g.empty:
                continue
            ax.plot(
                g["dap"],
                g[col],
                color=colors[loc],
                linewidth=2,
                marker="o",
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1,
                label=loc,
            )
            ax.annotate(
                loc,
                (g["dap"].iloc[-1], g[col].iloc[-1]),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=7,
                color=INK_2,
                va="center",
            )
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Days after planting", fontsize=8, color=INK_2)
        ax.margins(x=0.15)
    axes[0, 0].legend(frameon=False, fontsize=7, labelcolor=INK_2, loc="lower left")
    fig.tight_layout()
    return fig


def plot_pair_scatter(
    paired: pd.DataFrame,
    agreement: pd.DataFrame,
    locations: Sequence[str],
    xlabel: str,
    ylabel: str,
):
    """One panel per site: satellite vs UAV value at the best-matched dates, r in the title."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(locations, SITE_COLORS, strict=False))
    fig, axes = plt.subplots(1, len(locations), figsize=(3.2 * len(locations), 3.4), squeeze=False)
    for ax, loc in zip(axes[0], locations, strict=True):
        g = paired[paired["location"] == loc]
        a = agreement[agreement["location"] == loc]
        ax.scatter(g["sat_value"], g["uav_value"], s=8, color=colors[loc], alpha=0.5, linewidths=0)
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        rs = ", ".join(f"{r:.2f}" for r in a["pearson_r"])
        ax.set_title(f"{loc}\nr per date pair: {rs}", fontsize=8, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=8, color=INK_2)
    axes[0, 0].set_ylabel(ylabel, fontsize=8, color=INK_2)
    fig.tight_layout()
    return fig


def plot_green_masks(examples: Sequence[tuple[str, np.ndarray, np.ndarray, float]]):
    """Pairs of panels: UAV RGB and its green-vegetation mask, with the cover in the title.

    `examples` holds (title, rgb as H x W x 3 uint8, mask as H x W bool, green_cover).
    UAV images only: they are not Airbus imagery and can go in the report.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 6), squeeze=False)
    for i, (title, rgb, mask, cover) in enumerate(examples):
        axes[0, i].imshow(rgb, interpolation="nearest")
        axes[0, i].set_title(title, fontsize=7, color=INK)
        shown = np.where(mask[..., None], rgb, np.full_like(rgb, 235))
        axes[1, i].imshow(shown, interpolation="nearest")
        axes[1, i].set_title(f"green cover {cover:.0%}", fontsize=7, color=INK_2)
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(AXIS)
    fig.tight_layout()
    return fig
