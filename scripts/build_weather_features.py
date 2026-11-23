"""Build site-level ERA5-Land weather features up to each cut-off (stretch goal).

Milestone: Stretch / Semester 2
Output: data/processed/features/weather_daily.parquet
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", default="configs/dataset_maize_dryad.yaml", help="Path to YAML config."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(
        f"build_weather_features is not implemented yet (config={args.config})"
    )


if __name__ == "__main__":
    main()
