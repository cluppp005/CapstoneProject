"""Render labelled UAV/Pleiades sample pairs and mask diagnostics for visual QC.

Milestone: M2-M3
Output: outputs/figures/image_qc_report/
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
    raise NotImplementedError(f"preview_plot_pairs is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
