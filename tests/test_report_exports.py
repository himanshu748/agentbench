"""Execute the shared report's real inline script with synthetic browser APIs."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_shared_report_exports():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the offline JavaScript regression")
    subprocess.run([node, str(ROOT / "tests" / "report_exports.mjs")],
                   cwd=ROOT, check=True, timeout=15)
