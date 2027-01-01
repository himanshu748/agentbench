import asyncio
import json

import pytest

from backend import storage


@pytest.fixture
def reports_dir(tmp_path, monkeypatch):
    d = tmp_path / "reports"
    monkeypatch.setattr(storage, "REPORTS_DIR", str(d))
    monkeypatch.setattr(storage, "AFTER_SAVE", None)
    monkeypatch.setattr(storage, "ON_MISS", None)
    return d


def test_file_backend_round_trip_and_first_write_wins(reports_dir):
    run = {"run_id": "abc123", "suite_name": "S", "results": []}
    asyncio.run(storage.save_run(run))
    asyncio.run(storage.save_run({**run, "suite_name": "changed"}))
    assert json.loads((reports_dir / "abc123.json").read_text())["suite_name"] == "S"
    assert asyncio.run(storage.get_run("abc123"))["suite_name"] == "S"
    assert asyncio.run(storage.get_run("missing")) is None
    assert [p.name for p in reports_dir.iterdir()] == ["abc123.json"]  # no temp files left


@pytest.mark.parametrize("bad_id", ["../secret", "a/b", "..", "x" * 65, "a.json", "a b", ""])
def test_file_backend_rejects_unsafe_ids(reports_dir, tmp_path, bad_id):
    (tmp_path / "secret.json").write_text('{"leak": true}')
    assert asyncio.run(storage.get_run(bad_id)) is None
    asyncio.run(storage.save_run({"run_id": bad_id, "suite_name": "x"}))
    assert not list(tmp_path.glob("**/*.tmp"))
    assert set(p.name for p in tmp_path.rglob("*.json")) <= {"secret.json"}


def test_commit_hook_runs_after_save_and_reload_hook_only_on_a_miss(reports_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(storage, "AFTER_SAVE", lambda: calls.append("commit"))
    monkeypatch.setattr(storage, "ON_MISS", lambda: calls.append("reload"))
    asyncio.run(storage.save_run({"run_id": "r1", "suite_name": "S"}))
    assert asyncio.run(storage.get_run("r1"))["suite_name"] == "S"
    assert calls == ["commit"]  # found locally: no reload
    assert asyncio.run(storage.get_run("missing")) is None
    assert calls == ["commit", "reload"]


def test_report_committed_by_another_container_is_found_after_reload(reports_dir, monkeypatch):
    def reload_volume():  # stands in for volume.reload() pulling in another container's files
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "remote1.json").write_text('{"run_id": "remote1", "suite_name": "from cron"}')

    monkeypatch.setattr(storage, "ON_MISS", reload_volume)
    assert asyncio.run(storage.get_run("remote1"))["suite_name"] == "from cron"


def test_failing_hook_never_breaks_a_run(reports_dir, monkeypatch):
    def boom():
        raise RuntimeError("volume unavailable")

    monkeypatch.setattr(storage, "AFTER_SAVE", boom)
    asyncio.run(storage.save_run({"run_id": "r2", "suite_name": "S"}))  # must not raise


def test_sqlite_backend_still_used_without_reports_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "REPORTS_DIR", "")
    monkeypatch.setattr(storage, "DB_PATH", str(tmp_path / "x.db"))
    asyncio.run(storage.save_run({"run_id": "s1", "suite_name": "S"}))
    assert asyncio.run(storage.get_run("s1"))["suite_name"] == "S"


def test_persistence_can_be_disabled(monkeypatch):
    monkeypatch.setattr(storage, "ENABLED", False)
    asyncio.run(storage.save_run({"run_id": "nope", "suite_name": "S"}))
    assert asyncio.run(storage.get_run("nope")) is None


def test_persistence_is_enabled_by_a_reports_dir_or_a_db_path():
    # The flag is computed from the environment at import time; check the rule in a fresh process.
    import os
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parent.parent
    code = "from backend import storage; print(storage.ENABLED)"

    def enabled(**env):
        base = {k: v for k, v in os.environ.items() if not k.startswith("AGENTBENCH_")}
        out = subprocess.run([sys.executable, "-c", code], cwd=root, env={**base, **env},
                             capture_output=True, text=True, timeout=60, check=True)
        return out.stdout.strip() == "True"

    assert enabled(AGENTBENCH_DB="") is False
    assert enabled(AGENTBENCH_DB="/tmp/x.db") is True
    assert enabled(AGENTBENCH_DB="", AGENTBENCH_REPORTS_DIR="/tmp/reports") is True
