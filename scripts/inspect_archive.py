"""Count file formats, bytes and location/modality/time-point directories in the archive.

Milestone: M1
Output: outputs/metrics/archive_inventory.csv
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset_maize_dryad.yaml", help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"inspect_archive is not implemented yet (config={args.config})")


if __name__ == "__main__":
    main()
