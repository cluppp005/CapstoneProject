"""Compute Pleiades six-band statistics, NDVI/NDRE (after verification) and mask fractions.

Milestone: M3
Output: data/processed/features/pleiades_features.parquet
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", default="configs/image_processing.yaml", help="Path to YAML config."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(
        f"extract_pleiades_features is not implemented yet (config={args.config})"
    )


if __name__ == "__main__":
    main()
