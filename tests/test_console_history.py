"""Run the console's inline script with synthetic browser APIs."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_console_history():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the offline JavaScript regression")
    subprocess.run([node, "tests/console_history.mjs"], cwd=ROOT, check=True, timeout=15)
