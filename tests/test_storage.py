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
    monkeypatch.setattr(storage, "REPORTS_DIR", "")
    monkeypatch.setattr(storage, "DB_PATH", "")
    assert not storage.enabled()
    assert asyncio.run(storage.get_run("anything")) is None
