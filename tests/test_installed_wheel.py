"""Exercise the installed CLI and its bundled assets, outside the source tree."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent.parent


def _run(command, cwd, env):
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=120)


def _assert_ok(result):
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def test_wheel_installed_cli_runs_without_checkout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, source / name)
    for name in ("backend", "cli", "frontend", "suites"):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    external = tmp_path / "external"
    external.mkdir()
    wheels = tmp_path / "wheels"
    target = tmp_path / "installed"
    env = {**os.environ, "OPENROUTER_API_KEY": "", "AGENTBENCH_DB": "",
           "OPENROUTER_BASE_URL": "http://127.0.0.1:9"}
    for key in ("PYTHONPATH", "PYTHONHOME", "AGENTBENCH_MODELS"):
        env.pop(key, None)
    _assert_ok(_run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-index",
                     "--no-build-isolation", "--wheel-dir", str(wheels), "."],
                    source, env))
    wheel, = wheels.glob("*.whl")
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert "backend/main.py" in names
        assert "backend/frontend/index.html" in names
        assert "backend/frontend/app.html" in names
        assert "backend/frontend/report.html" in names
        assert "backend/frontend/result-rows.js" in names
        assert "backend/frontend/logo.svg" in names
        assert {f"backend/suites/{p.name}" for p in (ROOT / "suites").glob("*.yaml")} <= names
        assert any(name.endswith("/licenses/LICENSE") for name in names)
        assert not any(name.startswith(("frontend/", "suites/", "tests/"))
                       or name.endswith((".env", ".db")) for name in names)
    _assert_ok(_run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                     "--target", str(target), str(wheel)], external, env))

    # The installed wheel comes first, and the working directory is neither
    # the original checkout nor the tree used to build the wheel.
    env["PYTHONPATH"] = str(target)
    command = [sys.executable, "-m", "cli.agentbench", "run", "customer-support",
               "--models", "openai/gpt-4o-mini", "--local", "--json"]
    cli = _run(command, external, env)
    assert cli.returncode in (0, 1), cli.stderr
    report = json.loads(cli.stdout)
    assert report["status"] == "done"
    assert report["mock"] is True
    assert len(report["results"]) == 8
    stats = report["summary"]["per_model"][0]
    assert cli.returncode == (0 if stats["passed"] == stats["total"] else 1)

    # Check that the same installed backend owns its data and serves all
    # HTML routes and static assets in addition to loading built-in suites.
    smoke = """
import asyncio
from pathlib import Path
import httpx
from backend import main

assert Path(main.__file__).is_relative_to(Path(__import__('sys').argv[1]))

async def run():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                 base_url='http://agentbench.test') as client:
        assert (await client.get('/api/health')).json()['mock'] is True
        suites = (await client.get('/api/suites')).json()
        assert any(s['suite_id'] == 'customer-support' for s in suites)
        for path in ('/', '/app', '/r/demo', '/static/logo.svg', '/static/result-rows.js'):
            response = await client.get(path)
            assert response.status_code == 200, path
            assert response.content, path

asyncio.run(run())
"""
    _assert_ok(_run([sys.executable, "-c", smoke, str(target)], external, env))
