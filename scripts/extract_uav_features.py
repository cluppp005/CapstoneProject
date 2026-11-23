"""Compute per-plot UAV RGB statistics, vegetation/texture features and valid-pixel fractions.

Milestone: M3
Output: data/processed/features/uav_features.parquet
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
    raise NotImplementedError(f"extract_uav_features is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
