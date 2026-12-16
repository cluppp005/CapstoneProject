"""Wording, tables and charts for the demo, computed from the bundle's result tables.

No number or verdict is typed into the app: if the models change, the statements change too.
"""

from __future__ import annotations

from dataclasses import dataclass

import altair as alt
import pandas as pd

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
SITE_MEAN, POOLED = "SITE_MEAN", "ALL"
FUSED = "uav+pleiades"

# Label -> (modality, model) in results/metrics.csv; None = the demo model's type.
INPUTS = {
    "UAV": ("uav", None),
    "Satellite": ("pleiades", None),
    "UAV + satellite": (FUSED, None),
    "Hybrid only": ("none", "hybrid_mean"),
    "UAV + satellite + hybrid": (FUSED, "ridge_hybrid"),
}
BASELINE = "No model (training median)"
MODEL_NAMES = {"ridge": "Ridge", "random_forest": "Random Forest", "xgboost": "XGBoost"}
METRICS = {
    "Ranking (Pearson r)": ("pearson_r", "%.2f"),
    "RMSE (bu/acre)": ("rmse", "%.1f"),
    "MAE (bu/acre)": ("mae", "%.1f"),
    "R²": ("r2", "%.2f"),
}


@dataclass(frozen=True)
class Verdict:
    useful: bool
    text: str


def describe_rank(rank: int, n: int) -> str:
    """'Top 20%' or 'Bottom 33%': the nearer end of the ranking, 1 = highest yield."""
    if not 1 <= rank <= n:
        raise ValueError(f"rank {rank} outside 1..{n}")
    if rank / n <= 0.5:
        return f"Top {max(1, round(100 * rank / n))}%"
    return f"Bottom {max(1, round(100 * (n - rank + 1) / n))}%"


def site_r(metrics: pd.DataFrame, info: dict, location: str) -> float:
    """The demo model's ranking accuracy at a held-out site."""
    row = metrics[
        (metrics["site_set"] == info["site_set"])
        & (metrics["modality"] == info["modality"])
        & (metrics["model"] == info["model"])
        & (metrics["location"] == location)
    ]
    if len(row) != 1:
        raise ValueError(f"expected one result for {location}, found {len(row)}")
    return float(row["pearson_r"].iloc[0])


def ranking_verdict(location: str, r: float) -> Verdict:
    """Plain statement of whether the ranking can be used at a site."""
    if r >= 0.4:
        return Verdict(
            True,
            f"**The ranking is informative at {location}** (r = {r:.2f}). Expect it to separate "
            "stronger from weaker plots, with many individual mistakes.",
        )
    if r >= 0.2:
        return Verdict(
            False, f"**The ranking is weak at {location}** (r = {r:.2f}). Treat it as a hint only."
        )
    return Verdict(
        False,
        f"**The ranking does not work at {location}** (r = {r:.2f}). Do not rely on this "
        "prediction.",
    )


def difference_statement(row: pd.Series) -> str:
    """Compare two inputs; claims a difference only if the 95% interval excludes zero."""
    a, b, d = row["run"], row["minus"], row["difference"]
    interval = f"difference in r {d:+.2f}, 95% interval {row['lo']:+.2f} to {row['hi']:+.2f}"
    if row["lo"] > 0:
        return f"**{a}** ranks plots better than **{b}** ({interval})."
    if row["hi"] < 0:
        return f"**{a}** ranks plots worse than **{b}** ({interval})."
    return f"No clear difference between **{a}** and **{b}** ({interval})."


def comparison_table(
    metrics: pd.DataFrame, site_set: str, column: str, demo_model: str
) -> pd.DataFrame:
    """Rows: inputs. Columns: each held-out site with its number of test plots, then the mean."""
    sub = metrics[(metrics["site_set"] == site_set) & (metrics["location"] != POOLED)]
    rows = {BASELINE: (FUSED, "naive_median"), **INPUTS}
    out = {}
    for label, (modality, model) in rows.items():
        run = sub[(sub["modality"] == modality) & (sub["model"] == (model or demo_model))]
        names = [
            "Mean of sites" if loc == SITE_MEAN else f"{loc} ({n})"
            for loc, n in zip(run["location"], run["n"], strict=True)
        ]
        out[label] = pd.Series(run[column].to_numpy(), index=names)
    return pd.DataFrame(out).T.rename_axis("Input")


def model_type_table(metrics: pd.DataFrame, site_set: str, column: str) -> pd.DataFrame:
    """Site means of every tuned model type (rows) for each image input (columns)."""
    sub = metrics[
        (metrics["site_set"] == site_set)
        & (metrics["location"] == SITE_MEAN)
        & metrics["model"].isin(MODEL_NAMES)
    ]
    wide = sub.pivot(index="model", columns="modality", values=column)
    wide = wide.rename(index=MODEL_NAMES)[["uav", "pleiades", FUSED]]
    wide.columns = ["UAV", "Satellite", "UAV + satellite"]
    return wide.rename_axis("Model")


def ranking_chart(summary: pd.DataFrame, site_set: str) -> alt.LayerChart:
    """Mean within-site Pearson r per input with its 95% interval."""
    data = summary[summary["site_set"] == site_set]
    tips = [
        alt.Tooltip("label:N", title="Input"),
        alt.Tooltip("r:Q", title="Pearson r", format=".2f"),
        alt.Tooltip("lo:Q", title="95% from", format=".2f"),
        alt.Tooltip("hi:Q", title="95% to", format=".2f"),
    ]
    y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, grid=False))
    scale = alt.Scale(domain=[min(0.0, float(data["lo"].min())), float(data["hi"].max()) + 0.08])
    title = "Mean Pearson r within a held-out site (0 = no ranking ability, 1 = perfect)"
    base = alt.Chart(data).encode(y=y, tooltip=tips)
    line = base.mark_rule(strokeWidth=2, color=BLUE).encode(
        x=alt.X("lo:Q", title=title, scale=scale, axis=alt.Axis(tickCount=6, format=".1f")),
        x2="hi:Q",
    )
    dot = base.mark_point(size=110, filled=True, color=BLUE, opacity=1).encode(
        x=alt.X("r:Q", scale=scale)
    )
    text = base.mark_text(align="left", dx=8, fontSize=13).encode(
        x=alt.X("hi:Q", scale=scale), text=alt.Text("r:Q", format=".2f")
    )
    return (line + dot + text).properties(height=44 * len(data))


def level_chart(errors: pd.DataFrame) -> alt.LayerChart:
    """Mean measured vs mean predicted yield of each held-out site."""
    names = {"mean_yield": "Measured", "mean_prediction": "Predicted"}
    long = errors.melt("location", list(names), "kind", "yield_mean")
    long["kind"] = long["kind"].map(names)
    y = alt.Y("location:N", title=None, axis=alt.Axis(grid=False))
    line = (
        alt.Chart(errors)
        .mark_rule(strokeWidth=2, color="#c2c2c2")
        .encode(y=y, x="mean_yield:Q", x2="mean_prediction:Q")
    )
    dots = (
        alt.Chart(long)
        .mark_point(size=120, filled=True, opacity=1)
        .encode(
            y=y,
            x=alt.X(
                "yield_mean:Q", title="Mean yield of the site (bu/acre)", axis=alt.Axis(tickCount=6)
            ),
            color=alt.Color(
                "kind:N",
                title=None,
                scale=alt.Scale(domain=list(names.values()), range=[BLUE, ORANGE]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("location:N", title="Site"),
                alt.Tooltip("kind:N", title="Mean"),
                alt.Tooltip("yield_mean:Q", title="bu/acre", format=".0f"),
            ],
        )
    )
    return (line + dots).properties(height=44 * len(errors) + 30)


def site_scatter(site: pd.DataFrame, plot_id: str) -> alt.LayerChart:
    """Predicted vs measured yield for a whole site (columns y_pred, y_true), one plot marked."""
    data = site.rename_axis("plot_id").reset_index()
    lo = float(min(data["y_pred"].min(), data["y_true"].min(), 0))
    hi = float(max(data["y_pred"].max(), data["y_true"].max())) * 1.05
    scale = alt.Scale(domain=[lo, hi], nice=False)
    ticks = alt.Axis(tickCount=6)
    x = alt.X("y_true:Q", title="Measured yield (bu/acre)", scale=scale, axis=ticks)
    y = alt.Y("y_pred:Q", title="Predicted yield (bu/acre)", scale=scale, axis=ticks)
    tips = [
        alt.Tooltip("plot_id:N", title="Plot"),
        alt.Tooltip("y_true:Q", title="Measured", format=".0f"),
        alt.Tooltip("y_pred:Q", title="Predicted", format=".0f"),
    ]
    ends = pd.DataFrame({"y_true": [lo, hi], "y_pred": [lo, hi]})
    diagonal = (
        alt.Chart(ends).mark_line(color=GREY, strokeWidth=1.5, strokeDash=[6, 4]).encode(x=x, y=y)
    )
    others = (
        alt.Chart(data[data["plot_id"] != plot_id])
        .mark_circle(size=35, color=BLUE, opacity=0.35)
        .encode(x=x, y=y, tooltip=tips)
    )
    this = alt.Chart(data[data["plot_id"] == plot_id]).encode(x=x, y=y, tooltip=tips)
    dot = this.mark_point(
        size=200, filled=True, color=ORANGE, stroke="white", strokeWidth=2, opacity=1
    )
    label = this.mark_text(align="left", dx=12, fontSize=13, fontWeight="bold").encode(
        text=alt.value("This plot")
    )
    return (diagonal + others + dot + label).properties(width=460, height=460)
