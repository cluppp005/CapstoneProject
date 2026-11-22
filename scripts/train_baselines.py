"""Fit naive, Ridge, Random Forest and XGBoost baselines per modality set under frozen splits.

Milestone: M5
Output: model artifacts + outputs/metrics/metrics.json
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/evaluation.yaml", help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"train_baselines is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
