"""Audit ground truth: rows, plots, genotypes, locations, missing yield, duplicate keys.

Milestone: M1
Output: outputs/metrics/ground_truth_audit.json + summary CSV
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
    raise NotImplementedError(f"audit_ground_truth is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
