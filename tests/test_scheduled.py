import asyncio
import json

import httpx
import pytest

from backend import llm_client, runner, scheduled, storage

MODELS = ["openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"]


@pytest.fixture(autouse=True)
def no_persistence(monkeypatch):
    monkeypatch.setattr(storage, "REPORTS_DIR", "")
    monkeypatch.setattr(storage, "DB_PATH", "")


def test_run_checks_reports_pass_counts_and_state():
    report = asyncio.run(scheduled.run_checks(["customer-support"], MODELS, min_pass_rate=0.0))
    assert report["ok"] and report["mock"]
    (suite,) = report["suites"]
    assert suite["suite"] == "customer-support" and suite["recommended"] in MODELS
    assert set(report["state"]["customer-support"]) == set(MODELS)
    assert all(m["total"] > 0 for m in suite["models"].values())


def test_regression_is_flagged_against_previous_state():
    first = asyncio.run(scheduled.run_checks(["customer-support"], MODELS, min_pass_rate=0.0))
    # Pretend each model used to pass one more test than it does now.
    previous = {"customer-support": {m: n + 1 for m, n in first["state"]["customer-support"].items()}}
    again = asyncio.run(scheduled.run_checks(["customer-support"], MODELS, previous=previous,
                                             min_pass_rate=0.0))
    assert not again["ok"] and len(again["regressions"]) == len(MODELS)
    assert "customer-support / openai/gpt-4o-mini" in "\n".join(again["regressions"])
    # Improvements and unseen models are not regressions.
    better = {"customer-support": {m: max(n - 1, 0) for m, n in first["state"]["customer-support"].items()}}
    assert asyncio.run(scheduled.run_checks(["customer-support"], MODELS, previous=better,
                                            min_pass_rate=0.0))["ok"]


def test_gate_fails_when_best_model_is_below_threshold(monkeypatch):
    async def all_fail(suite, models):
        results = [{"model": m, "pass": False, "cost_usd": 0.0, "latency_ms": 1, "input": "x",
                    "category": "conciseness"} for m in models]
        return {"run_id": "r1", "status": "done", "results": results,
                "summary": runner._recommend(results, models)}

    monkeypatch.setattr(scheduled.runner, "run_sync", all_fail)
    report = asyncio.run(scheduled.run_checks(["customer-support"], MODELS[:1], min_pass_rate=0.5))
    assert not report["ok"] and "needs 50%" in report["gate_failures"][0]


def test_a_crashed_run_is_a_gate_failure_not_an_exception(monkeypatch):
    async def broken(suite, models):
        return {"run_id": "r2", "status": "error", "error": "boom", "summary": None}

    monkeypatch.setattr(scheduled.runner, "run_sync", broken)
    report = asyncio.run(scheduled.run_checks(["customer-support"], MODELS[:1]))
    assert not report["ok"] and "boom" in report["gate_failures"][0]
    assert report["state"] == {}  # a failed run must not overwrite the baseline


def test_unknown_suite_and_model_are_rejected_up_front():
    with pytest.raises(ValueError, match="unknown suite"):
        asyncio.run(scheduled.run_checks(["nope"], MODELS))
    with pytest.raises(ValueError, match="unknown model"):
        asyncio.run(scheduled.run_checks(["customer-support"], ["not/a-model"]))


def test_yaml_path_suites_are_supported(tmp_path):
    f = tmp_path / "mybot.yaml"
    f.write_text("name: My Bot\nsystem_prompt: be brief\ntests:\n"
                 "  - input: Summarize this\n    category: conciseness\n")
    report = asyncio.run(scheduled.run_checks([str(f)], MODELS[:1], min_pass_rate=0.0))
    assert report["suites"][0]["suite"] == "mybot"
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: nothing\n")
    with pytest.raises(ValueError, match="needs system_prompt and tests"):
        asyncio.run(scheduled.run_checks([str(bad)], MODELS[:1]))


def test_format_report_links_runs():
    report = {"ok": False, "mock": False, "regressions": ["s / m: 8 -> 6 of 8 passed"],
              "gate_failures": [], "suites": [{"suite": "s", "run_id": "abc", "recommended": "m",
                                               "pass_rate": 0.75}]}
    text = scheduled.format_report(report, "https://ab.example.com/")
    assert "FAILED" in text and "https://ab.example.com/r/abc" in text
    assert "REGRESSION s / m: 8 -> 6 of 8 passed" in text


def test_notify_posts_slack_and_discord_fields(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.read())
        return httpx.Response(204)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(scheduled.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    asyncio.run(scheduled.notify("https://hooks.example.com/x", "hello"))
    assert seen["body"] == {"text": "hello", "content": "hello"}


def test_run_from_env_keeps_state_alerts_and_exit_code(monkeypatch, tmp_path, capsys):
    state = tmp_path / "state.json"
    sent = []

    async def fake_notify(url, text):
        sent.append((url, text))

    monkeypatch.setattr(scheduled, "notify", fake_notify)
    monkeypatch.setenv("AGENTBENCH_SCHEDULE_MODELS", ",".join(MODELS))
    monkeypatch.setenv("AGENTBENCH_SCHEDULE_SUITES", "customer-support")
    monkeypatch.setenv("AGENTBENCH_SCHEDULE_STATE", str(state))
    monkeypatch.setenv("AGENTBENCH_MIN_PASS_RATE", "0")
    monkeypatch.setenv("AGENTBENCH_ALERT_WEBHOOK", "https://hooks.example.com/x")

    assert asyncio.run(scheduled.run_from_env())["ok"] and sent == []
    saved = json.loads(state.read_text())
    assert set(saved["customer-support"]) == set(MODELS)

    # Raise the remembered baseline so the next run counts as a regression.
    state.write_text(json.dumps({"customer-support": {m: 99 for m in MODELS}}))
    assert not asyncio.run(scheduled.run_from_env())["ok"]
    assert len(sent) == 1 and "REGRESSION" in sent[0][1]
    assert "AgentBench scheduled check FAILED" in capsys.readouterr().out

    monkeypatch.delenv("AGENTBENCH_SCHEDULE_MODELS")
    with pytest.raises(SystemExit):
        asyncio.run(scheduled.run_from_env())
    assert llm_client.MOCK  # the whole file ran offline
