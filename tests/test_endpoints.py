import asyncio
import json

import httpx
import pytest

from backend import llm_client

ENDPOINT_CFG = json.dumps({"modal": {
    "base_url": "https://acme--vllm.modal.run/v1/",
    "api_key": "${TEST_VLLM_KEY}",
    "models": ["Qwen/Qwen2.5-7B-Instruct"],
    "timeout": 90,
    "wait": 30,
}})


@pytest.fixture
def modal_endpoint(monkeypatch):
    """Register a custom endpoint the same way import-time config does."""
    monkeypatch.setenv("TEST_VLLM_KEY", "vllm-secret")
    endpoints = llm_client._load_endpoints(ENDPOINT_CFG)
    models = {f"{n}:{m}": (n, m) for n, e in endpoints.items() for m in e["models"]}
    monkeypatch.setattr(llm_client, "ENDPOINTS", endpoints)
    monkeypatch.setattr(llm_client, "ENDPOINT_MODELS", models)
    monkeypatch.setattr(llm_client, "PRICE_TABLE", {**llm_client.PRICE_TABLE,
                                                    "modal:Qwen/Qwen2.5-7B-Instruct": (0.0, 0.0)})
    monkeypatch.setattr(llm_client, "MOCK", False)
    return "modal:Qwen/Qwen2.5-7B-Instruct"


def _mock_transport(monkeypatch, handler):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(llm_client.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))


def test_load_endpoints_parses_and_normalizes(monkeypatch):
    monkeypatch.setenv("TEST_VLLM_KEY", "vllm-secret")
    e = llm_client._load_endpoints(ENDPOINT_CFG)["modal"]
    assert e["base_url"] == "https://acme--vllm.modal.run/v1"
    assert e["api_key"] == "vllm-secret"
    assert (e["price"], e["timeout"], e["wait"]) == ((0.0, 0.0), 90.0, 30.0)
    assert llm_client._load_endpoints("") == {}


@pytest.mark.parametrize("raw", [
    "not json",
    "[]",
    '{"Bad Name": {"base_url": "https://x/v1", "models": ["m"]}}',
    '{"modal": {"base_url": "ftp://x", "models": ["m"]}}',
    '{"modal": {"base_url": "https://x/v1", "models": []}}',
    '{"modal": {"base_url": "https://x/v1", "models": ["m"], "price": [1]}}',
])
def test_load_endpoints_rejects_bad_config(raw):
    with pytest.raises(RuntimeError, match="AGENTBENCH_ENDPOINTS"):
        llm_client._load_endpoints(raw)


def test_endpoint_model_is_routed_with_its_own_key_and_model_name(monkeypatch, modal_endpoint):
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["referer"] = request.headers.get("http-referer")
        seen["body"] = json.loads(request.read())
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}],
                                         "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 10}})

    _mock_transport(monkeypatch, handler)
    r = asyncio.run(llm_client.chat(modal_endpoint, [{"role": "user", "content": "x"}], json_mode=True))
    assert r["error"] is None and r["content"] == "hi"
    assert seen["url"] == "https://acme--vllm.modal.run/v1/chat/completions"
    assert seen["auth"] == "Bearer vllm-secret"
    assert seen["referer"] is None  # OpenRouter attribution headers stay on OpenRouter calls
    assert seen["body"]["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert r["cost_usd"] == 0.0  # self-hosted models are free per token by default


def test_endpoint_waits_out_a_cold_start(monkeypatch, modal_endpoint):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, text="no containers")
        return httpx.Response(200, json={"choices": [{"message": {"content": "up"}}], "usage": {}})

    async def no_sleep(_):
        return None

    _mock_transport(monkeypatch, handler)
    monkeypatch.setattr(llm_client.asyncio, "sleep", no_sleep)
    r = asyncio.run(llm_client.chat(modal_endpoint, [{"role": "user", "content": "x"}]))
    assert r["error"] is None and r["content"] == "up" and len(calls) == 3


def test_endpoint_gives_up_after_wait_budget(monkeypatch, modal_endpoint):
    def handler(request):
        return httpx.Response(503, text="no containers")

    async def no_sleep(_):
        return None

    clock = iter(range(0, 10_000, 20))
    _mock_transport(monkeypatch, handler)
    monkeypatch.setattr(llm_client.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(llm_client.time, "monotonic", lambda: next(clock))
    r = asyncio.run(llm_client.chat(modal_endpoint, [{"role": "user", "content": "x"}]))
    assert r["content"] == "" and "503" in r["error"]


def test_openrouter_models_do_not_retry_503(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="down")

    _mock_transport(monkeypatch, handler)
    monkeypatch.setattr(llm_client, "MOCK", False)
    monkeypatch.setattr(llm_client, "API_KEY", "sk-or-test")
    r = asyncio.run(llm_client.chat("openai/gpt-4o-mini", [{"role": "user", "content": "x"}]))
    assert r["error"] and len(calls) == 1


def test_openrouter_model_without_key_reports_a_clear_error(monkeypatch, modal_endpoint):
    monkeypatch.setattr(llm_client, "API_KEY", "")
    r = asyncio.run(llm_client.chat("openai/gpt-4o-mini", [{"role": "user", "content": "x"}]))
    assert "OPENROUTER_API_KEY is not set" in r["error"]


def test_is_known_and_catalog_refresh_keep_endpoint_models(monkeypatch, modal_endpoint):
    monkeypatch.setattr(llm_client, "AVAILABLE_MODELS", ["openai/gpt-4o-mini", modal_endpoint])
    monkeypatch.setattr(llm_client, "CATALOG_IDS", set())
    assert llm_client.is_known(modal_endpoint)
    assert not llm_client.is_known("modal:other-model")
    llm_client.apply_catalog([{"id": "openai/gpt-4o-mini", "pricing": {"prompt": "0.0000002",
                                                                       "completion": "0.0000006"},
                               "architecture": {"output_modalities": ["text"]}}])
    assert llm_client.AVAILABLE_MODELS == ["openai/gpt-4o-mini", modal_endpoint]
