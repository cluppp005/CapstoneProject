"""Uncertainty and error analysis on saved predictions, plus the M5 report figures."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from agrifusion.features.qc import GRID, INK, INK_2, SITE_COLORS, _style


def _weighted_r(t: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pearson r for every row of the bootstrap weight matrix `w` (draws x plots)."""
    n = w.sum(axis=1)
    mt, mp = w @ t / n, w @ p / n
    cov = w @ (t * p) / n - mt * mp
    vt, vp = w @ t**2 / n - mt**2, w @ p**2 / n - mp**2
    return cov / np.sqrt(vt * vp)


def bootstrap_site_mean_r(
    runs: dict[str, pd.DataFrame], n_boot: int = 2000, seed: int = 42
) -> pd.DataFrame:
    """Bootstrap draws of the site-mean Pearson r, one column per run.

    Hybrids are resampled (all plots of a hybrid together, the same draw for every run and site),
    so differences between columns are paired. Sites are NOT resampled: intervals describe
    these sites and say nothing about the spread over new sites.
    """
    first = next(iter(runs.values()))
    hybrids = np.sort(first["genotype"].unique())
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(hybrids), np.full(len(hybrids), 1 / len(hybrids)), size=n_boot)
    out = {}
    for name, df in runs.items():
        per_site = []
        for _, g in df.groupby("location"):
            w = counts[:, np.searchsorted(hybrids, g["genotype"].to_numpy())].astype(float)
            t, p = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
            per_site.append(_weighted_r(t - t.mean(), p - p.mean(), w))
        out[name] = np.mean(per_site, axis=0)
    return pd.DataFrame(out)


def partial_r(y: np.ndarray, x: np.ndarray, control: np.ndarray) -> float:
    """Correlation of y and x after removing the linear effect of `control` from both."""
    c = np.column_stack([np.ones(len(control)), control])
    resid = [v - c @ np.linalg.lstsq(c, v, rcond=None)[0] for v in (y, x)]
    return float(np.corrcoef(*resid)[0, 1])


def level_and_spread_error(preds: pd.DataFrame) -> pd.DataFrame:
    """Split each site's MSE into level error (bias^2) and the within-site remainder."""
    rows = []
    for loc, g in preds.groupby("location"):
        err = (g["y_pred"] - g["y_true"]).to_numpy()
        mse = float(np.mean(err**2))
        rows.append(
            {
                "location": loc,
                "n": len(g),
                "mean_yield": g["y_true"].mean(),
                "mean_prediction": g["y_pred"].mean(),
                "bias": err.mean(),
                "rmse": np.sqrt(mse),
                "rmse_without_bias": err.std(),
                "level_share_of_mse": err.mean() ** 2 / mse,
                "sd_yield": g["y_true"].std(ddof=0),
                "sd_prediction": g["y_pred"].std(ddof=0),
            }
        )
    return pd.DataFrame(rows)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_observed_predicted(preds: pd.DataFrame, locations: Sequence[str]):
    """One panel per held-out site, shared axes, with the 1:1 line."""
    plt = _plt()
    lo = min(preds["y_true"].min(), preds["y_pred"].min()) - 5
    hi = max(preds["y_true"].max(), preds["y_pred"].max()) + 5
    fig, axes = plt.subplots(1, len(locations), figsize=(3 * len(locations), 3.5), sharey=True)
    for ax, loc, color in zip(axes, locations, SITE_COLORS, strict=False):
        g = preds[preds["location"] == loc]
        r = np.corrcoef(g["y_true"], g["y_pred"])[0, 1]
        rmse = np.sqrt(np.mean((g["y_pred"] - g["y_true"]) ** 2))
        _style(ax)
        ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--")
        ax.scatter(g["y_true"], g["y_pred"], s=12, color=color, alpha=0.5, linewidths=0)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.set_title(f"{loc}\nr = {r:.2f}, RMSE = {rmse:.0f}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Observed yield (bu/acre)", fontsize=8, color=INK_2)
    axes[0].set_ylabel("Predicted yield (bu/acre)", fontsize=8, color=INK_2)
    fig.tight_layout()
    return fig


def plot_residuals_by_nitrogen(preds: pd.DataFrame, locations: Sequence[str], rate_col: str):
    """Residual (prediction - observed) distribution per nitrogen rate, one panel per site."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(locations), figsize=(3 * len(locations), 3.5), sharey=True)
    for ax, loc, color in zip(axes, locations, SITE_COLORS, strict=False):
        g = preds[preds["location"] == loc]
        rates = sorted(g[rate_col].unique())
        groups = [(g["y_pred"] - g["y_true"])[g[rate_col] == x] for x in rates]
        _style(ax)
        ax.axhline(0, color=INK_2, linewidth=1, linestyle="--")
        box = ax.boxplot(groups, widths=0.5, patch_artist=True, showfliers=False)
        for patch in box["boxes"]:
            patch.set(facecolor=color, alpha=0.55, linewidth=0)
        for part in ("medians", "whiskers", "caps"):
            for line in box[part]:
                line.set(color=INK, linewidth=1.2)
        ax.set_xticks(range(1, len(rates) + 1), [f"{x:g}" for x in rates])
        ax.set_title(loc, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Nitrogen rate (lb/acre)", fontsize=8, color=INK_2)
    axes[0].set_ylabel("Predicted − observed (bu/acre)", fontsize=8, color=INK_2)
    fig.tight_layout()
    return fig


def plot_site_mean_r(summary: pd.DataFrame):
    """Dot and interval per run: site-mean Pearson r (columns: label, r, lo, hi)."""
    plt = _plt()
    s = summary.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(s) + 1.2))
    _style(ax)
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlim(min(0, s["lo"].min()) - 0.02, s["hi"].max() + 0.06)
    ax.hlines(s.index, s["lo"], s["hi"], color=SITE_COLORS[0], linewidth=2)
    ax.scatter(s["r"], s.index, s=64, color=SITE_COLORS[0], edgecolor="white", zorder=3)
    for i, row in s.iterrows():
        ax.annotate(
            f"{row['r']:.2f}", (row["hi"], i), xytext=(6, 0), textcoords="offset points",
            fontsize=8, color=INK, va="center",
        )  # fmt: skip
    ax.set_yticks(s.index, s["label"], fontsize=9, color=INK)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlabel("Mean within-site Pearson r, 95% bootstrap interval", fontsize=8, color=INK_2)
    fig.tight_layout()
    return fig
