"""Join labelled plots with UAV/Pleiades image filenames and actual acquisition dates.

Milestone: M2
Output: data/interim/manifests/image_manifest.parquet, missing_image_report.csv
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
    raise NotImplementedError(f"build_image_manifest is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
