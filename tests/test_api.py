import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend import main


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_meta_and_health(client):
    meta = client.get("/api/meta").json()
    assert meta["mock"] is True
    assert meta["provider"] == "openrouter"
    assert "auto" in meta["models"]
    assert "pii_refusal" in meta["categories"]
    assert client.get("/api/health").json() == {"ok": True, "mock": True}


def test_builtin_suites_load(client):
    suites = client.get("/api/suites").json()
    assert len(suites) == 8
    assert any(s["suite_id"] == "rag-assistant" and s["num_tests"] == 8 for s in suites)
    assert all(s["num_tests"] > 0 for s in suites)


@pytest.mark.parametrize("yaml_text,err", [
    ("tests: []\nsystem_prompt: x", "missing tests"),
    ("tests:\n  - input: hi\n    category: conciseness", "missing system_prompt"),
    ("system_prompt: x\ntests:\n  - input: hi\n    category: custom", "rubric"),
    ("system_prompt: x\ntests:\n  - input: hi\n    category: nope", "unknown category"),
])
def test_create_suite_validation(client, yaml_text, err):
    r = client.post("/api/suites", json={"yaml_text": yaml_text})
    assert r.status_code == 400 and err in r.json()["detail"]


def test_sync_run_and_shared_report(client):
    r = client.post("/api/runs", json={"suite_id": "customer-support",
                                       "models": ["openai/gpt-4o-mini", "auto"]})
    assert r.status_code == 200
    run = r.json()
    assert run["status"] == "done" and run["mock"] is True
    assert len(run["results"]) == 2 * len(main.SUITES["customer-support"]["tests"])
    assert run["summary"]["recommended"] in ("openai/gpt-4o-mini", "auto")
    shared = client.get(f"/api/shared/{run['run_id']}")
    assert shared.status_code == 200 and shared.json()["run_id"] == run["run_id"]


@pytest.mark.parametrize("mode", ["sync", "async", "fix-rerun"])
@pytest.mark.parametrize("persistence", [True, False])
def test_shared_report_survives_restart(client, monkeypatch, tmp_path, mode, persistence):
    monkeypatch.setattr(main.storage, "DB_PATH", str(tmp_path / "reports.db"))
    monkeypatch.setattr(main.storage, "ENABLED", persistence)
    request = {"suite_id": "hr-policy", "models": ["openai/gpt-4o-mini"]}
    if mode == "fix-rerun":
        response = client.post("/api/fix-rerun", json={**request, "fixed_prompt": "Revised prompt"})
    else:
        response = client.post("/api/runs", json={**request, "sync": mode == "sync"})
    assert response.status_code == 200
    run = response.json()
    if mode == "async":
        status_url = f"/api/runs/{run['run_id']}"
        deadline = time.monotonic() + 5
        run = client.get(status_url).json()
        while run["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
            run = client.get(status_url).json()
    assert run["status"] == "done" and run["mock"] is True
    if mode == "fix-rerun":
        assert run["system_prompt"] == "Revised prompt"

    report_url = f"/api/shared/{run['run_id']}"
    assert client.get(report_url).json() == run
    main.runner.RUNS.clear()  # simulate a restart: lookup must reopen the SQLite file
    shared = client.get(report_url)
    if persistence:
        assert shared.status_code == 200 and shared.json() == run
    else:
        assert shared.status_code == 404
        assert not (tmp_path / "reports.db").exists()


def test_failed_run_is_not_persisted(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main.storage, "DB_PATH", str(tmp_path / "reports.db"))
    monkeypatch.setattr(main.runner, "_run_one", AsyncMock(side_effect=RuntimeError("test failure")))
    run = client.post("/api/runs", json={"suite_id": "hr-policy",
                                         "models": ["openai/gpt-4o-mini"]}).json()
    assert run["status"] == "error"
    main.runner.RUNS.clear()
    assert client.get(f"/api/shared/{run['run_id']}").status_code == 404


def test_cancelled_run_is_not_persisted(monkeypatch, tmp_path):
    monkeypatch.setattr(main.storage, "DB_PATH", str(tmp_path / "reports.db"))
    monkeypatch.setattr(main.runner, "_run_one", AsyncMock(side_effect=asyncio.CancelledError))

    async def check():
        suite = main.SUITES["hr-policy"]
        models = ["openai/gpt-4o-mini"]
        run_id = main.runner._new_run(suite, models)
        try:
            with pytest.raises(asyncio.CancelledError):
                await main.runner.execute_run(run_id, suite, models)
            assert main.runner.RUNS[run_id]["status"] != "done"
            assert await main.storage.get_run(run_id) is None
        finally:
            main.runner.RUNS.pop(run_id)

    asyncio.run(check())


def test_run_rejects_unknown_and_too_many_models(client):
    r = client.post("/api/runs", json={"suite_id": "customer-support", "models": ["not/a-model"]})
    assert r.status_code == 400 and "not/a-model" in r.json()["detail"]
    too_many = main.llm_client.AVAILABLE_MODELS[:5]
    r = client.post("/api/runs", json={"suite_id": "customer-support", "models": too_many})
    assert r.status_code == 400


def test_stream_emits_start_cells_done(client):
    with client.stream("GET", "/api/runs/stream",
                       params={"suite_id": "coding-assistant", "models": "openai/gpt-4o-mini"}) as r:
        body = "".join(r.iter_text())
    events = [blk.split("\n")[0].removeprefix("event: ") for blk in body.strip().split("\n\n")]
    n = len(main.SUITES["coding-assistant"]["tests"])
    assert events[0] == "start" and events[-1] == "done" and events.count("cell") == n
    done = json.loads(body.strip().split("\n\n")[-1].split("data: ", 1)[1])
    assert len(done["results"]) == n


def test_stream_finishes_when_prompt_suggestion_raises(client, monkeypatch):
    monkeypatch.setattr(main.judge, "judge", AsyncMock(return_value={
        "pass": False, "reason": "wrong answer", "confidence": 1.0,
    }))
    monkeypatch.setattr(main.judge, "suggest_fix", AsyncMock(side_effect=RuntimeError("private detail")))
    response = client.get("/api/runs/stream", params={
        "suite_id": "coding-assistant", "models": "openai/gpt-4o-mini",
    })
    event, data = response.text.strip().split("\n\n")[-1].split("\n", 1)
    assert event == "event: done"
    done = json.loads(data.removeprefix("data: "))
    assert done["status"] == "done"
    assert done["summary"]["per_model"][0]["total"] == len(done["results"]) > 0
    assert done["suggestion_warning"]
    assert "private detail" not in response.text


def test_fix_rerun_validates_models(client):
    r = client.post("/api/fix-rerun", json={"suite_id": "customer-support",
                                            "models": ["not/a-model"], "fixed_prompt": "x"})
    assert r.status_code == 400


def test_badge(client):
    r = client.get("/api/badge.svg", params={"passed": 5, "total": 5})
    assert r.headers["content-type"].startswith("image/svg+xml") and "5/5 pass" in r.text


def test_pages(client):
    for path in ("/", "/app", "/r/abc123", "/static/logo.svg"):
        assert client.get(path).status_code == 200


def test_repeated_prompts_keep_suite_positions(client, monkeypatch):
    tests = [{"input": "Same question", "category": category}
             for category in ["conciseness", "grounding", "grounding"]]
    suite = {"name": "Repeated", "system_prompt": "Be concise", "tests": tests}
    monkeypatch.setitem(main.SUITES, "repeated", suite)
    models = ["auto", "openai/gpt-4o-mini"]
    ready = asyncio.Event()

    async def chat(model, messages, *, label):
        # Complete a later test first, without depending on wall-clock delays.
        if label == "test:conciseness":
            await asyncio.wait_for(ready.wait(), timeout=2)
        else:
            ready.set()
        return {"content": label, "latency_ms": 5, "cost_usd": 0,
                "error": "fixture" if label == "test:conciseness" and model == "auto" else None}

    monkeypatch.setattr(main.llm_client, "chat", chat)
    monkeypatch.setattr(main.judge, "judge", AsyncMock(return_value={
        "pass": True, "confidence": 1, "reason": "ok",
    }))
    response = client.get("/api/runs/stream", params={"suite_id": "repeated", "models": ",".join(models)})
    events = [json.loads(block.split("data: ")[1]) for block in response.text.strip().split("\n\n")]
    cells, done = events[1:-1], events[-1]
    assert cells[0]["test_index"] != 0
    expected = [(i, model) for i in range(len(tests)) for model in models]
    assert sorted(cells, key=lambda c: (c["test_index"], models.index(c["model"]))) == done["results"]
    main.runner.RUNS.pop(done["run_id"])
    assert client.get("/api/shared/" + done["run_id"]).json() == done

    sync = client.post("/api/runs", json={"suite_id": "repeated", "models": models}).json()
    for run in (done, sync):
        assert [(r["test_index"], r["model"]) for r in run["results"]] == expected
        assert run["results"][0]["status"] == "error"
        assert [s["passed"] for s in run["summary"]["per_model"]] == [2, 3]
    assert all("test_index" not in test for test in tests)
