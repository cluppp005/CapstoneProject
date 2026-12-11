"""Build the plot-to-image manifest: one row per plot image, joined to labels and actual dates."""

from __future__ import annotations

import io
from collections.abc import Iterable, Mapping

import pandas as pd

from agrifusion.data.archive import ArchiveMember
from agrifusion.data.ground_truth import PLOT_KEY, normalize_experiment

PLOT_ID_SEP = "-"


def make_plot_id(location: str, experiment_norm: str, range_: int, row: int) -> str:
    """Deterministic plot ID from the plot key, e.g. 'Ames-4231-10-2'."""
    parts = [str(location), str(experiment_norm), str(int(range_)), str(int(row))]
    if any(not p or p in {"None", "nan"} or PLOT_ID_SEP in p for p in parts):
        raise ValueError(f"Cannot build a plot ID from {parts}")
    return PLOT_ID_SEP.join(parts)


def add_plot_id(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `plot_id` column; rows with an incomplete key get <NA>."""
    out = df.copy()
    complete = out[PLOT_KEY].notna().all(axis=1)
    out["plot_id"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[complete, "plot_id"] = [
        make_plot_id(*vals) for vals in out.loc[complete, PLOT_KEY].itertuples(index=False)
    ]
    return out


def image_table(
    members: Iterable[ArchiveMember], experiment_aliases: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """One row per plot image in the archive (field-level images and other files are dropped)."""
    rows = [
        {
            "modality": m.modality,
            "location": m.location,
            "timepoint": m.timepoint,
            "experiment": m.experiment,
            "experiment_norm": normalize_experiment(m.experiment, experiment_aliases),
            "range": m.range,
            "row": m.row,
            "archive_member": m.path,
            "file_size_bytes": m.size_bytes,
            "extension": m.extension,
            "parse_issue": m.parse_issue,
        }
        for m in members
        if m.is_plot_image
    ]
    df = add_plot_id(pd.DataFrame(rows))
    dup = df.duplicated(["plot_id", "modality", "timepoint"], keep=False)
    if dup.any():
        raise ValueError(f"Duplicate plot images:\n{df.loc[dup, 'archive_member'].tolist()}")
    return df


def attach_dates(images: pd.DataFrame, dates: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Add the acquisition date and days after planting (from the plot's own planting date).

    `dates` is the output of `load_collection_dates`. Every image must get a date; a missing one
    means the dates workbook and the archive disagree, which is an error, not a gap.
    """
    out = images.merge(
        dates[["location", "modality", "timepoint", "acquisition_date"]],
        on=["location", "modality", "timepoint"],
        how="left",
        validate="many_to_one",
    )
    undated = out[out["acquisition_date"].isna()]
    if len(undated):
        combos = undated[["location", "modality", "timepoint"]].drop_duplicates()
        raise ValueError(f"Images without an acquisition date:\n{combos.to_string(index=False)}")

    planting = add_plot_id(gt.dropna(subset=PLOT_KEY))[["plot_id", "plantingDate"]]
    out = out.merge(planting, on="plot_id", how="left", validate="many_to_one")
    out["days_after_planting"] = (out["acquisition_date"] - out["plantingDate"]).dt.days.astype(
        "Int64"
    )
    return out.drop(columns="plantingDate")


def read_image_header(data: bytes, extension: str) -> dict:
    """Read size, band layout and georeferencing from image bytes without decoding pixels."""
    ext = extension.lower()
    if ext == "png":
        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            return {
                "width": im.width,
                "height": im.height,
                "band_count": len(im.getbands()),
                "dtype": "uint8" if im.mode in {"RGB", "RGBA", "L", "LA"} else im.mode,
                "color_mode": im.mode,
                "band_descriptions": "|".join(im.getbands()),
                "crs": None,
                "pixel_size": None,
                "bounds": None,
                "nodata": None,
            }
    if ext in {"tif", "tiff"}:
        import rasterio

        with rasterio.MemoryFile(data) as mf, mf.open() as r:
            dtypes = set(r.dtypes)
            return {
                "width": r.width,
                "height": r.height,
                "band_count": r.count,
                "dtype": dtypes.pop() if len(dtypes) == 1 else "|".join(r.dtypes),
                "color_mode": None,
                "band_descriptions": "|".join(d or "" for d in r.descriptions),
                "crs": r.crs.to_string() if r.crs else None,
                "pixel_size": float(abs(r.transform.a)),
                "bounds": "|".join(f"{v:.2f}" for v in r.bounds),
                "nodata": r.nodata,
            }
    raise ValueError(f"Unsupported image extension: {extension!r}")


def plots_table(gt: pd.DataFrame, manifest: pd.DataFrame, target: str) -> pd.DataFrame:
    """One row per ground-truth row with a complete key, plus image-coverage flags."""
    expected_tp = manifest.groupby("modality")["timepoint"].nunique()
    plots = add_plot_id(gt.dropna(subset=PLOT_KEY))
    counts = (
        manifest.groupby(["plot_id", "modality"])["timepoint"]
        .nunique()
        .unstack(fill_value=0)
        .rename(columns=lambda m: f"n_{m}_timepoints")
    )
    plots = plots.merge(counts, left_on="plot_id", right_index=True, how="left")
    complete = pd.Series(True, index=plots.index)
    for mod, n in expected_tp.items():
        col = f"n_{mod}_timepoints"
        plots[col] = plots[col].fillna(0).astype(int)
        complete &= plots[col] == n
    plots["has_yield"] = plots[target].notna()
    plots["all_timepoints_both_modalities"] = complete
    plots["model_ready"] = plots["has_yield"] & complete
    return plots


def missing_image_report(
    gt: pd.DataFrame, manifest: pd.DataFrame, dates: pd.DataFrame, target: str
) -> pd.DataFrame:
    """List every expected-but-missing image and every image without a matching label row.

    Expected images per plot come from the dates workbook (location x modality x time point).
    """
    labelled = add_plot_id(gt.dropna(subset=PLOT_KEY))
    expected = labelled[["plot_id", "location", target]].merge(
        dates[["location", "modality", "timepoint"]], on="location"
    )
    have = manifest[["plot_id", "modality", "timepoint"]].assign(_have=True)
    missing = expected.merge(have, on=["plot_id", "modality", "timepoint"], how="left")
    missing = missing[missing["_have"].isna()].assign(
        issue="label_row_without_image",
        detail=lambda d: d[target].map(lambda y: "has_yield" if pd.notna(y) else "no_yield"),
    )

    # Label rows without an experiment cannot be keyed. Check whether one sits at the image's
    # position, as given or with range and row swapped (seen at Scottsbluff in M2).
    orphan = manifest[~manifest["plot_id"].isin(labelled["plot_id"])].copy()
    blank = gt[gt["experiment_norm"].isna()].dropna(subset=["range", "row"])
    same = {(loc, int(r), int(c)) for loc, r, c in blank[["location", "range", "row"]].values}
    swapped = {(loc, int(c), int(r)) for loc, r, c in blank[["location", "range", "row"]].values}

    def _detail(key: tuple) -> str:
        if key in same:
            return "blank_experiment_row_same_position"
        if key in swapped:
            return "blank_experiment_row_swapped_range_row"
        return "no_label_row"

    orphan["issue"] = "image_without_label_row"
    orphan["detail"] = [
        _detail((loc, int(r), int(c))) for loc, r, c in orphan[["location", "range", "row"]].values
    ]

    cols = ["issue", "detail", "plot_id", "location", "modality", "timepoint"]
    extra = ["experiment", "range", "row", "archive_member"]
    report = pd.concat([missing[cols], orphan[cols + extra]], ignore_index=True)
    return report.sort_values(
        ["issue", "location", "plot_id", "modality", "timepoint"]
    ).reset_index(drop=True)
