"""Build the canonical ML dataset: one row per plot x prediction cut-off.

For each modality, only images acquired on or before the cut-off are used:
- latest group  `<prefix>__<feature>`: the feature from the latest such image (primary set);
- summary group `<prefix>__<feature>__mean`: mean over those images, and
  `<prefix>__<feature>__change`: latest minus first (NaN when only one image exists).
Each row also records which images it used (`<prefix>_source_date`, `_source_dap`, `_n_images`).
The target stays in its own column under its source name and is never a feature.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Cutoff:
    name: str
    date: pd.Timestamp
    primary: bool = False


def parse_cutoffs(entries: Iterable[Mapping]) -> list[Cutoff]:
    cutoffs = [Cutoff(e["name"], pd.Timestamp(e["date"]), bool(e.get("primary"))) for e in entries]
    if sum(c.primary for c in cutoffs) != 1:
        raise ValueError("exactly one cut-off must be primary")
    if len({c.name for c in cutoffs}) != len(cutoffs):
        raise ValueError("cut-off names must be unique")
    return cutoffs


def feature_columns(
    table: pd.DataFrame, metadata: Iterable[str], exclude_patterns: Iterable[str]
) -> list[str]:
    """Columns of a feature table that are canopy features (not metadata, not excluded)."""
    meta = set(metadata)
    patterns = [re.compile(p) for p in exclude_patterns]
    cols = [c for c in table.columns if c not in meta and not any(p.fullmatch(c) for p in patterns)]
    non_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(table[c])]
    if non_numeric:
        raise ValueError(f"non-numeric feature columns (exclude them in the config): {non_numeric}")
    return cols


def check_feature_names(columns: Iterable[str], forbidden_substrings: Iterable[str]) -> None:
    """Raise if any feature name contains a forbidden substring (yield, date, ...).

    Underscores and case are ignored, so "standcount" also catches "totalStandCount".
    """

    def norm(s: str) -> str:
        return s.replace("_", "").lower()

    bad = {c: s for c in columns for s in forbidden_substrings if norm(s) in norm(c)}
    if bad:
        raise ValueError(f"forbidden feature columns: {bad}")


def aggregate_modality(
    table: pd.DataFrame, features: list[str], prefix: str, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """One row per plot from images acquired on or before `cutoff` (index: plot_id)."""
    if table.duplicated(["plot_id", "acquisition_date"]).any():
        raise ValueError(f"{prefix}: several images of one plot on the same date")
    used = table[table["acquisition_date"] <= cutoff].sort_values(["plot_id", "acquisition_date"])
    g = used.groupby("plot_id", sort=True)
    first, last = g.first(), g.last()
    out = pd.DataFrame(index=last.index)
    out[f"{prefix}_source_date"] = last["acquisition_date"]
    out[f"{prefix}_source_dap"] = last["days_after_planting"]
    out[f"{prefix}_n_images"] = g.size()

    latest = last[features].add_prefix(f"{prefix}__")
    mean = g[features].mean().add_prefix(f"{prefix}__").add_suffix("__mean")
    change = (last[features] - first[features]).add_prefix(f"{prefix}__").add_suffix("__change")
    change[out[f"{prefix}_n_images"] < 2] = np.nan
    return pd.concat([out, latest, mean, change], axis=1)


def feature_groups(features_by_prefix: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """Names of the dataset columns in each feature group, e.g. 'uav_latest', 'sat_summary'."""
    groups = {}
    for prefix, feats in features_by_prefix.items():
        groups[f"{prefix}_latest"] = [f"{prefix}__{f}" for f in feats]
        groups[f"{prefix}_summary"] = [
            f"{prefix}__{f}__{s}" for s in ("mean", "change") for f in feats
        ]
    return groups


def build_ml_dataset(
    plots: pd.DataFrame,
    tables: Mapping[str, tuple[pd.DataFrame, list[str]]],
    cutoffs: list[Cutoff],
    target: str,
    context_columns: Iterable[str] = (),
    uav_unreliable_locations: Iterable[str] = (),
) -> pd.DataFrame:
    """Join plots with per-modality aggregates for every cut-off.

    `plots`: the modelling plots (one row each, with plot_id, location and the target).
    `tables`: {prefix: (feature table, feature column names)}.
    Every plot must have at least one image per modality before every cut-off.
    """
    if plots["plot_id"].duplicated().any():
        raise ValueError("plots must have one row per plot_id")
    base_cols = ["plot_id", "location", *[c for c in context_columns if c != "location"]]
    base = plots[base_cols + [target]].set_index("plot_id").sort_index()
    unreliable = set(uav_unreliable_locations)
    parts = []
    for cut in cutoffs:
        frame = base.copy()
        aggs = []
        for prefix, (table, feats) in tables.items():
            agg = aggregate_modality(
                table[table["plot_id"].isin(base.index)], feats, prefix, cut.date
            )
            missing = base.index.difference(agg.index)
            if len(missing):
                raise ValueError(
                    f"{cut.name}: {len(missing)} plots have no {prefix} image on or before "
                    f"{cut.date.date()}, e.g. {list(missing[:3])}"
                )
            aggs.append(agg)
        frame = frame.join(aggs, how="left")
        frame.insert(1, "cutoff", cut.name)
        frame.insert(2, "cutoff_date", cut.date)
        frame.insert(3, "is_primary_cutoff", cut.primary)
        frame.insert(4, "uav_reliable", ~frame["location"].isin(unreliable))
        parts.append(frame.reset_index())
    out = pd.concat(parts, ignore_index=True)
    if {"uav_source_date", "sat_source_date"} <= set(out.columns):
        out["uav_sat_gap_days"] = (out["uav_source_date"] - out["sat_source_date"]).dt.days
    # Put the target last so it is easy to see it is separate.
    return out[[c for c in out.columns if c != target] + [target]]


def validate_ml_dataset(
    df: pd.DataFrame, prefixes: Iterable[str], groups: Mapping[str, list[str]], target: str
) -> None:
    """Raise if a row uses an image after its cut-off, a key repeats, or the target is a feature."""
    if df.duplicated(["plot_id", "cutoff"]).any():
        raise ValueError("duplicate plot_id x cutoff rows")
    for p in prefixes:
        late = df[f"{p}_source_date"] > df["cutoff_date"]
        if late.any():
            raise ValueError(f"{late.sum()} rows use a {p} image after the cut-off")
    all_feats = [c for cols in groups.values() for c in cols]
    if target in all_feats:
        raise ValueError("target is listed as a feature")
    missing = set(all_feats) - set(df.columns)
    if missing:
        raise ValueError(f"feature columns missing from the dataset: {sorted(missing)[:5]}")
    latest = [c for name, cols in groups.items() if name.endswith("_latest") for c in cols]
    if not np.isfinite(df[latest].to_numpy(dtype=float)).all():
        raise ValueError("non-finite values in latest-image features")
    if df[target].isna().any():
        raise ValueError("missing target values")
