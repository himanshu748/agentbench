from urllib.parse import quote

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from backend.auth import TokenAuth


@pytest.fixture
def client():
    app = FastAPI()

    @app.get("/api/meta")
    def meta():
        return {"ok": True}

    @app.post("/api/runs")
    def runs():
        return {"ran": True}

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/badge.svg")
    def badge():
        return {"badge": True}

    @app.get("/api/shared/{run_id}")
    def shared(run_id: str):
        return {"run_id": run_id}

    @app.get("/")
    def landing():
        return {"page": True}

    return TestClient(TokenAuth(app, token="s3cret"))


@pytest.mark.parametrize("method,path", [("GET", "/api/meta"), ("POST", "/api/runs")])
def test_protected_routes_reject_missing_or_wrong_token(client, method, path):
    assert client.request(method, path).status_code == 401
    r = client.request(method, path, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert client.request(method, path, headers={"Authorization": "Basic s3cret"}).status_code == 401


@pytest.mark.parametrize("method,path", [("GET", "/api/meta"), ("POST", "/api/runs")])
def test_bearer_header_and_cookie_both_work(client, method, path):
    assert client.request(method, path, headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.request(method, path, headers={"Authorization": "bearer s3cret"}).status_code == 200
    assert client.request(method, path, cookies={"ab_token": "s3cret"}).status_code == 200
    assert client.request(method, path, cookies={"ab_token": "wrong"}).status_code == 401


@pytest.mark.parametrize("path", ["/", "/api/health", "/api/badge.svg", "/api/shared/abc123"])
def test_pages_health_badge_and_shared_reports_stay_open(client, path):
    assert client.get(path).status_code == 200


def test_requires_a_token():
    with pytest.raises(ValueError):
        TokenAuth(FastAPI(), token="")


def test_main_app_enforces_token_when_configured(monkeypatch):
    from backend import main

    locked = TokenAuth(main.app, token="t0k")
    c = TestClient(locked)
    assert c.get("/api/meta").status_code == 401
    assert c.get("/api/meta", headers={"Authorization": "Bearer t0k"}).status_code == 200
    assert c.get("/api/health").status_code == 200
    assert c.get("/app").status_code == 200  # the console must load so it can ask for the token


def test_env_var_turns_auth_on_at_import_time():
    import os
    import pathlib
    import subprocess
    import sys

    code = (
        "from starlette.testclient import TestClient\n"
        "from backend.main import app\n"
        "c = TestClient(app)\n"
        "print(c.get('/api/meta').status_code,"
        " c.get('/api/meta', headers={'Authorization': 'Bearer abc'}).status_code,"
        " c.get('/api/health').status_code)\n"
    )
    root = pathlib.Path(__file__).resolve().parent.parent
    env = {**os.environ, "AGENTBENCH_API_TOKEN": "abc", "OPENROUTER_API_KEY": "", "AGENTBENCH_DB": ""}
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=root, env=env,
                         capture_output=True, text=True, timeout=60, check=True)
    assert out.stdout.split()[-3:] == ["401", "200", "200"]


def test_cookie_value_is_url_decoded_like_the_console_sets_it():
    # The console stores encodeURIComponent(token); "s3cret" has no special characters,
    # so also check a token that does.
    app = FastAPI()

    @app.get("/api/meta")
    def meta():
        return {"ok": True}

    token = "example token/with spaces"  # placeholder with characters that need URL-encoding
    c = TestClient(TokenAuth(app, token=token))
    encoded = quote(token, safe="")
    assert c.get("/api/meta", headers={"Cookie": f"ab_token={encoded}"}).status_code == 200
    assert c.get("/api/meta", headers={"Cookie": f"ab_token={encoded[:-3]}"}).status_code == 401
