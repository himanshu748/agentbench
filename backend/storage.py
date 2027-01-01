"""Run report persistence, so /r/<run_id> links survive restarts.

Two backends, chosen by environment:
  AGENTBENCH_REPORTS_DIR  One JSON file per report in this directory. Preferred on
                          network volumes (e.g. Modal Volumes) where several
                          processes must not write the same file.
  AGENTBENCH_DB           SQLite file (default data/agentbench.db in the repo root).
                          Set to an empty string to disable persistence.
The reports directory wins when both are set.

Hosts with a commit/reload step can set AFTER_SAVE and ON_MISS. AFTER_SAVE runs in the
worker thread after a write; ON_MISS runs when a report is not found, then the read is retried.
"""
import asyncio
import json
import os
import pathlib
import re
import sqlite3
import uuid

from . import llm_client  # noqa: F401  (ensures .env is loaded first)

_DEFAULT = pathlib.Path(__file__).resolve().parent.parent / "data" / "agentbench.db"
DB_PATH = os.environ.get("AGENTBENCH_DB", str(_DEFAULT))
REPORTS_DIR = os.environ.get("AGENTBENCH_REPORTS_DIR", "")
ENABLED = bool(REPORTS_DIR or DB_PATH)
AFTER_SAVE = None
ON_MISS = None

_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _connect() -> sqlite3.Connection:
    if DB_PATH != ":memory:":
        pathlib.Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, suite_name TEXT, "
                 "created_at TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT NOT NULL)")
    return conn


def _save_sqlite(run: dict):
    conn = _connect()
    try:
        with conn:
            conn.execute("INSERT OR IGNORE INTO runs (id, suite_name, payload) VALUES (?, ?, ?)",
                         (run["run_id"], run.get("suite_name"), json.dumps(run)))
    finally:
        conn.close()


def _get_sqlite(run_id: str) -> dict | None:
    conn = _connect()
    try:
        row = conn.execute("SELECT payload FROM runs WHERE id = ?", (run_id,)).fetchone()
    finally:
        conn.close()
    return json.loads(row[0]) if row else None


def _report_path(run_id: str) -> pathlib.Path | None:
    # run_id comes straight from the URL: never let it escape the reports directory.
    if not _SAFE_ID.fullmatch(run_id):
        return None
    return pathlib.Path(REPORTS_DIR) / f"{run_id}.json"


def _save_file(run: dict):
    path = _report_path(str(run["run_id"]))
    if path is None:
        raise ValueError("unsafe run id")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return  # same semantics as INSERT OR IGNORE
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(run), encoding="utf-8")
    os.replace(tmp, path)  # readers never see a half-written report


def _get_file(run_id: str) -> dict | None:
    path = _report_path(run_id)
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save(run: dict):
    (_save_file if REPORTS_DIR else _save_sqlite)(run)
    if AFTER_SAVE:
        AFTER_SAVE()


def _get(run_id: str) -> dict | None:
    read = _get_file if REPORTS_DIR else _get_sqlite
    found = read(run_id)
    if found is None and ON_MISS:
        ON_MISS()  # e.g. reload a volume another container committed to
        found = read(run_id)
    return found


async def save_run(run: dict):
    """Best-effort persist; a storage failure never breaks a benchmark."""
    if not ENABLED:
        return
    try:
        await asyncio.to_thread(_save, run)
    except Exception:
        pass


async def get_run(run_id: str) -> dict | None:
    if not ENABLED:
        return None
    try:
        return await asyncio.to_thread(_get, run_id)
    except Exception:
        return None
