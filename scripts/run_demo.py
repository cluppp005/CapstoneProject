"""Launch the offline AgriFusion Streamlit demo.

Milestone: M6-M7
Usage: uv run python scripts/run_demo.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def main() -> None:
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(APP)]))


if __name__ == "__main__":
    main()
