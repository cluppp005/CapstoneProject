"""Launch the offline AgriFusion Streamlit demo on this computer only.

Milestone: M6-M7
Needs the demo bundle (scripts/build_demo_bundle.py, or a copy of data/processed/demo/).

Usage:
  uv run python scripts/run_demo.py [--port 8501]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    args = parser.parse_args()
    bundle = Path(os.environ.get("AGRIFUSION_DEMO_DIR", ROOT / "data/processed/demo"))
    if not (bundle / "bundle.json").is_file():
        sys.exit(f"No demo bundle in {bundle}. Run scripts/build_demo_bundle.py first.")
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.port", str(args.port)]
    if args.no_browser:
        cmd += ["--server.headless", "true"]
    # Run from the repo root so .streamlit/config.toml (localhost only, no telemetry) applies.
    sys.exit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
