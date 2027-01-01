import json
import os
import pathlib
import subprocess
import sys
from unittest.mock import Mock

import pytest

from cli import agentbench

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_cli_local_mode_runs_suite_yaml():
    env = {**os.environ, "OPENROUTER_API_KEY": ""}
    p = subprocess.run([sys.executable, "cli/agentbench.py", "run", "suites/customer-support.yaml",
                        "--models", "openai/gpt-4o-mini,anthropic/claude-haiku-4.5", "--local"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode in (0, 1), p.stderr
    assert "SHIP ->" in p.stdout and "MOCK MODE" in p.stdout


def test_cli_reports_unreachable_server():
    env = {**os.environ, "AGENTBENCH_URL": "http://127.0.0.1:9"}
    p = subprocess.run([sys.executable, "cli/agentbench.py", "run", "customer-support",
                        "--models", "auto"], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode != 0 and "cannot reach AgentBench" in p.stderr


def test_cli_sends_token_to_a_protected_server():
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"detail": "unauthorized"}')

        do_POST = do_GET

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    try:
        run = lambda env: subprocess.run(  # noqa: E731
            [sys.executable, "cli/agentbench.py", "run", "customer-support", "--models", "auto"],
            cwd=ROOT, env={**os.environ, "AGENTBENCH_URL": url, **env}, capture_output=True,
            text=True, timeout=60, check=False)
        no_token = run({"AGENTBENCH_TOKEN": ""})
        with_token = run({"AGENTBENCH_TOKEN": "abc"})
    finally:
        srv.shutdown()
    assert "set AGENTBENCH_TOKEN" in no_token.stderr and seen[0] is None
    assert "set AGENTBENCH_TOKEN" not in with_token.stderr and seen[-1] == "Bearer abc"


@pytest.mark.parametrize("options", [[], ["--local"]], ids=["http", "local"])
@pytest.mark.parametrize("directory", [True, False], ids=["directory", "permission-denied"])
def test_cli_rejects_unreadable_suite_before_api_init(tmp_path, monkeypatch, capsys, options, directory):
    suite = tmp_path / "suite.yaml"
    if directory:
        suite.mkdir()
    else:
        suite.touch()
        monkeypatch.setattr(pathlib.Path, "read_text", Mock(side_effect=PermissionError("permission denied")))

    def unexpected_api(*args):
        pytest.fail("unreadable suites should be rejected before initializing the API")

    monkeypatch.setattr(agentbench, "LocalApi", unexpected_api)
    monkeypatch.setattr(agentbench, "HttpApi", unexpected_api)
    args = ["agentbench", "run", str(suite), "--models", "auto", "--no-color"]
    monkeypatch.setattr(sys, "argv", args + options)
    with pytest.raises(SystemExit) as exc:
        agentbench.main()
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.startswith(f"error: cannot read suite '{suite}': ")
    if not directory:
        assert "permission denied" in output.err


@pytest.mark.parametrize("json_mode", [False, True])
@pytest.mark.parametrize("passed", [None, True, False])
def test_cli_run_output_and_exit_status(monkeypatch, capsys, json_mode, passed):
    model = "test/model"
    run = {"status": "error", "models": [model], "results": [], "summary": None,
           "error": "synthetic benchmark failure"}
    if passed is not None:
        run = {
            "status": "done", "models": [model],
            "results": [{"model": model, "category": "grounding", "pass": passed,
                         "status": "done", "latency_ms": 1, "cost_usd": 0, "reason": "fixture"}],
            "summary": {"recommended": model, "reason": "fixture",
                        "per_model": [{"model": model, "passed": int(passed), "total": 1}]},
        }

    class StubApi:
        label = "stub"

        def __init__(self, base):
            pass

        def __call__(self, path, payload):
            assert path == "/api/runs"
            assert payload == {"suite_id": "synthetic-suite", "models": [model], "sync": True}
            return run

    args = ["agentbench", "run", "synthetic-suite", "--models", model]
    monkeypatch.setattr(sys, "argv", args + (["--json"] if json_mode else []))
    monkeypatch.setattr(agentbench, "HttpApi", StubApi)
    with pytest.raises(SystemExit) as exc:
        agentbench.main()
    output = capsys.readouterr()
    assert exc.value.code == (0 if passed else 1)
    if json_mode:
        assert json.loads(output.out) == run
    elif passed is None:
        assert output.out == ""
        assert "benchmark failed" in output.err
        assert "synthetic benchmark failure" in output.err
    else:
        assert "SHIP ->" in output.out
        assert ("PASS" if passed else "FAIL") in output.out
