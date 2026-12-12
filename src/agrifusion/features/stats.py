"""Summary statistics over valid pixels only (padding and undefined index values excluded)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SUPPORTED_STATS = ("mean", "median", "std", "p10", "p90", "sum")


def masked_stats(values: np.ndarray, valid: np.ndarray, stats: Sequence[str]) -> dict[str, float]:
    """Statistics of `values` over pixels that are valid and finite.

    Returns NaN for every statistic when no such pixel exists. `std` is the population standard
    deviation (ddof=0); percentiles use linear interpolation.
    """
    unknown = set(stats) - set(SUPPORTED_STATS)
    if unknown:
        raise ValueError(f"Unsupported statistics: {sorted(unknown)}")
    v = np.asarray(values, dtype=float)[np.asarray(valid, dtype=bool)]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {s: float("nan") for s in stats}
    # One partial sort for all percentiles (median = 50th percentile, linear interpolation).
    pct = {"p10": 10, "median": 50, "p90": 90}
    wanted = [s for s in stats if s in pct]
    q = dict(zip(wanted, np.percentile(v, [pct[s] for s in wanted]), strict=True)) if wanted else {}
    funcs = {"mean": np.mean, "std": np.std, "sum": np.sum}
    return {s: float(q[s]) if s in q else float(funcs[s](v)) for s in stats}
