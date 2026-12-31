"""Exercise the console clipboard controls with offline browser fixtures."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_console_clipboard():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the offline JavaScript regression")
    subprocess.run([node, "tests/console_clipboard.mjs"], cwd=ROOT, check=True, timeout=15)
