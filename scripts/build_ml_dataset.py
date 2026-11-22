"""Build one row per plot x cut-off from features available by the cut-off; persist splits.

Milestone: M4
Output: data/processed/datasets/ml_dataset.parquet, data/splits/
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"build_ml_dataset is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
