"""Grouped cross-validation folds: leave-one-location-out, genotype folds and random folds.

Every function returns one row per plot with a `fold` column: the fold in which that plot is a
TEST plot. Its training set is every other fold (within the same location for the genotype and
random schemes). Fold assignment uses only numpy's seeded generator and sorted inputs, so the same
plots and seed always give the same files, independent of the scikit-learn version.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMES = ("lolo", "genotype_kfold", "random_kfold")
SPLIT_COLUMNS = ["plot_id", "location", "genotype", "fold"]


def _base(plots: pd.DataFrame, location_col: str, genotype_col: str) -> pd.DataFrame:
    if plots["plot_id"].duplicated().any():
        dups = plots.loc[plots["plot_id"].duplicated(), "plot_id"].head(5).tolist()
        raise ValueError(f"plot_id must be unique; duplicates: {dups}")
    out = plots[["plot_id", location_col, genotype_col]].rename(
        columns={location_col: "location", genotype_col: "genotype"}
    )
    if out.isna().any().any():
        raise ValueError("plot_id, location and genotype must not be missing")
    return out.sort_values("plot_id").reset_index(drop=True)


def lolo_folds(
    plots: pd.DataFrame, location_col: str = "location", genotype_col: str = "genotype"
) -> pd.DataFrame:
    """One fold per location: fold k holds out the k-th location in sorted order."""
    out = _base(plots, location_col, genotype_col)
    order = {loc: k for k, loc in enumerate(sorted(out["location"].unique()))}
    out["fold"] = out["location"].map(order).astype(int)
    out["test_location"] = out["location"]
    return out


def genotype_folds(
    plots: pd.DataFrame,
    n_folds: int,
    seed: int,
    location_col: str = "location",
    genotype_col: str = "genotype",
) -> pd.DataFrame:
    """Within each location, assign whole genotypes to folds so that fold sizes are balanced.

    Genotypes are shuffled with the seed, then placed largest first (stable sort, so ties keep the
    shuffled order) into the fold with the fewest plots so far. Repeated check hybrids therefore
    do not pile up in one fold.
    """
    out = _base(plots, location_col, genotype_col)
    out["fold"] = -1
    rng = np.random.default_rng(seed)
    for loc in sorted(out["location"].unique()):
        in_loc = out["location"] == loc
        sizes = out.loc[in_loc, "genotype"].value_counts().sort_index()
        if len(sizes) < n_folds:
            raise ValueError(f"{loc}: {len(sizes)} genotypes, fewer than {n_folds} folds")
        shuffled = sizes.iloc[rng.permutation(len(sizes))]
        ordered = shuffled.sort_values(ascending=False, kind="stable")
        load = np.zeros(n_folds, dtype=int)
        assign = {}
        for genotype, size in ordered.items():
            k = int(np.argmin(load))  # lowest index among the least-loaded folds
            assign[genotype] = k
            load[k] += size
        out.loc[in_loc, "fold"] = out.loc[in_loc, "genotype"].map(assign)
    out["fold"] = out["fold"].astype(int)
    return out


def random_folds(
    plots: pd.DataFrame,
    n_folds: int,
    seed: int,
    location_col: str = "location",
    genotype_col: str = "genotype",
) -> pd.DataFrame:
    """Diagnostic only: within each location, shuffle plots and deal them into folds."""
    out = _base(plots, location_col, genotype_col)
    out["fold"] = -1
    rng = np.random.default_rng(seed)
    for loc in sorted(out["location"].unique()):
        idx = out.index[out["location"] == loc]
        if len(idx) < n_folds:
            raise ValueError(f"{loc}: {len(idx)} plots, fewer than {n_folds} folds")
        out.loc[idx[rng.permutation(len(idx))], "fold"] = np.arange(len(idx)) % n_folds
    out["fold"] = out["fold"].astype(int)
    return out


def validate_folds(
    folds: pd.DataFrame,
    expected_plot_ids: Iterable[str],
    scheme: str,
    n_folds: int | None = None,
) -> None:
    """Raise ValueError if a split breaks a leakage rule.

    Checked for every scheme: each expected plot appears exactly once (so it is a test plot in
    exactly one fold) and no other plots appear. For "lolo": each fold holds exactly one location
    and each location sits in exactly one fold. For "genotype_kfold": within a location, no
    genotype is in two folds. For the within-location schemes: every location uses n_folds folds.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    ids = folds["plot_id"]
    if ids.duplicated().any():
        raise ValueError(f"{scheme}: plots in more than one fold: {ids[ids.duplicated()].head(5)}")
    expected = set(expected_plot_ids)
    missing, extra = expected - set(ids), set(ids) - expected
    if missing or extra:
        raise ValueError(f"{scheme}: {len(missing)} plots missing, {len(extra)} unexpected")
    if folds["fold"].isna().any() or (folds["fold"] < 0).any():
        raise ValueError(f"{scheme}: unassigned plots")

    if scheme == "lolo":
        if (folds.groupby("fold")["location"].nunique() != 1).any():
            raise ValueError("lolo: a fold holds more than one location")
        if (folds.groupby("location")["fold"].nunique() != 1).any():
            raise ValueError("lolo: a location is split across folds")
        return

    if n_folds is not None:
        per_loc = folds.groupby("location")["fold"].nunique()
        if (per_loc != n_folds).any():
            raise ValueError(f"{scheme}: locations without {n_folds} folds: {per_loc.to_dict()}")
    if scheme == "genotype_kfold":
        spread = folds.groupby(["location", "genotype"])["fold"].nunique()
        if (spread > 1).any():
            raise ValueError(f"genotype_kfold: genotypes in several folds: {spread[spread > 1]}")


def train_test_masks(
    folds: pd.DataFrame, scheme: str, fold: int, location: str | None = None
) -> tuple[pd.Series, pd.Series]:
    """Boolean (train, test) masks over `folds` rows for one fold.

    LOLO: test = the held-out location, train = all other locations. Within-location schemes need
    `location`: test = that location's fold, train = that location's other folds; other locations
    are in neither set.
    """
    if scheme == "lolo":
        test = folds["fold"] == fold
        return ~test, test
    if location is None:
        raise ValueError(f"{scheme} folds are defined within a location; pass location")
    in_loc = folds["location"] == location
    test = in_loc & (folds["fold"] == fold)
    return in_loc & ~test, test


def exclude_locations(folds: pd.DataFrame, locations: Iterable[str]) -> pd.DataFrame:
    """Sensitivity analysis: drop locations from training and testing; keep the other folds."""
    return folds[~folds["location"].isin(set(locations))].reset_index(drop=True)


def plot_ids_digest(plot_ids: Iterable[str]) -> str:
    """SHA-256 of the sorted, newline-joined plot ids: identifies the set of plots split."""
    return hashlib.sha256("\n".join(sorted(plot_ids)).encode("utf-8")).hexdigest()


def split_to_csv_bytes(folds: pd.DataFrame) -> bytes:
    """Canonical CSV bytes (sorted rows, fixed columns, LF endings) so hashes match across OSes."""
    cols = SPLIT_COLUMNS + [c for c in ("test_location",) if c in folds.columns]
    text = folds[cols].sort_values("plot_id").to_csv(index=False, lineterminator="\n")
    return text.encode("utf-8")


def fold_counts(folds: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Test plots per location and fold, as {location: {fold: n}} with string keys for JSON."""
    counts = folds.groupby(["location", "fold"]).size()
    return {
        loc: {str(int(k)): int(n) for k, n in grp.droplevel(0).items()}
        for loc, grp in counts.groupby(level=0)
    }


def read_split(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"plot_id": str, "location": str, "genotype": str})
