"""Run the CPU-only E6 aggregate checks in the existing test suite."""

import subprocess
import sys
from pathlib import Path


def test_e6_correspondence_release():
    folder = Path(__file__).resolve().parents[1] / "experiment_results" / "e6_correspondence"
    subprocess.run([sys.executable, "-I", str(folder / "test_results.py")], check=True)
