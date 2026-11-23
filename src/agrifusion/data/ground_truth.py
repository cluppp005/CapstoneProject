"""Load and normalize ground-truth labels and acquisition dates from the Dryad maize archive."""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping

import pandas as pd

# Columns that together identify one labelled plot (verified unique in M1 audit).
PLOT_KEY = ["location", "experiment_norm", "range", "row"]

MODALITY_LABELS = {"satellite": "pleiades", "uav": "uav"}


def read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    """Read an archive member by its file name (searched anywhere in the archive)."""
    hits = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == name]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one '{name}' in archive, found {hits}")
    return archive.read(hits[0])


def normalize_experiment(value: object, aliases: Mapping[str, str] | None = None) -> str | None:
    """Lower-case experiment labels and apply documented typo aliases (e.g. Hyrbrids)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    norm = str(value).strip().lower()
    aliases = {k.lower(): v.lower() for k, v in (aliases or {}).items()}
    return aliases.get(norm, norm)


def load_ground_truth(raw_csv: bytes, experiment_aliases: Mapping[str, str] | None = None):
    df = pd.read_csv(io.BytesIO(raw_csv), low_memory=False, dtype={"qrCode": "string"})
    df["experiment_norm"] = df["experiment"].map(
        lambda v: normalize_experiment(v, experiment_aliases)
    )
    df["plantingDate"] = pd.to_datetime(df["plantingDate"], errors="coerce")
    return df


def parse_time_label(label: str) -> tuple[str, int]:
    """'Satellite  TP3' -> ('pleiades', 3)."""
    m = re.match(r"^\s*(satellite|uav)\s+tp\s*(\d+)\s*$", str(label), re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized image/time label: {label!r}")
    return MODALITY_LABELS[m[1].lower()], int(m[2])


def load_collection_dates(
    raw_xlsx: bytes, location_aliases: Mapping[str, str] | None = None, sheet: str = "Sheet1"
) -> pd.DataFrame:
    """Return one row per location x modality x time point with the actual acquisition date.

    Only the tidy sheet is used; other sheets in the workbook are the authors' scratch analysis.
    """
    raw = pd.read_excel(io.BytesIO(raw_xlsx), sheet_name=sheet)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    # Either separate "Image" (Satellite/UAV) and "time" (TP1..) columns, or one combined column.
    label_col = next(c for c in raw.columns if "image" in c)
    labels = raw[label_col].astype(str)
    if "time" in raw.columns and label_col != "time":
        labels = labels + " " + raw["time"].astype(str)
    parsed = labels.map(parse_time_label)
    out = pd.DataFrame(
        {
            "location_source": raw["location"].str.strip(),
            "modality": parsed.str[0],
            "timepoint": parsed.str[1].astype(int),
            "acquisition_date": pd.to_datetime(raw["date"]),
        }
    )
    aliases = dict(location_aliases or {})
    out.insert(0, "location", out["location_source"].map(lambda v: aliases.get(v, v)))
    return out.sort_values(["location", "modality", "timepoint"]).reset_index(drop=True)


def add_days_after_planting(dates: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Attach the location's planting date range and the resulting DAP range to each date."""
    planting = (
        gt.dropna(subset=["plantingDate"])
        .groupby("location")["plantingDate"]
        .agg(planting_date_min="min", planting_date_max="max", n_planting_dates="nunique")
        .reset_index()
    )
    out = dates.merge(planting, on="location", how="left")
    out["dap_min"] = (out["acquisition_date"] - out["planting_date_max"]).dt.days
    out["dap_max"] = (out["acquisition_date"] - out["planting_date_min"]).dt.days
    return out
