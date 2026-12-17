import os
import pathlib
import subprocess
import sys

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
