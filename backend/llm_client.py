"""Single point of model-provider integration (OpenRouter).

Every LLM call in AgentBench (test execution, judge scoring, red team
generation, prompt fixes) goes through chat(). No other module talks to a
model provider.

Config (env, or a .env file in the repo root):
  OPENROUTER_API_KEY      OpenRouter key. If unset, the client runs in MOCK mode
                          so the whole flow works offline without credentials.
  OPENROUTER_BASE_URL     API base (default https://openrouter.ai/api/v1). Any
                          OpenAI-compatible gateway with the same shape works.
  AGENTBENCH_JUDGE_MODEL  Judge / red team / prompt-fix model.
  AGENTBENCH_MODELS       Comma-separated model ids shown in the console.
"""
import os
import re
import time
import json
import random
import hashlib
import asyncio

import httpx

# Minimal .env loader so the key never lives in code or shell history.
_env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(_env_file):
    with open(_env_file) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                k, _, v = _line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
PROJECT_URL = "https://github.com/himanshu748/agentbench"


def _load_endpoints(raw: str) -> dict:
    """Parse AGENTBENCH_ENDPOINTS: extra OpenAI-compatible servers (vLLM on Modal, Ollama, ...).

    {"modal": {"base_url": "https://.../v1", "api_key": "${VLLM_API_KEY}",
               "models": ["Qwen/Qwen2.5-7B-Instruct"], "price": [0, 0],
               "timeout": 120, "wait": 600}}

    Models are addressed as "<name>:<model>", e.g. "modal:Qwen/Qwen2.5-7B-Instruct".
    `wait` is how many seconds to keep retrying 502/503/504 and connection errors,
    which is how a scale-to-zero server answers while a GPU container boots.
    """
    if not raw.strip():
        return {}
    try:
        cfg = json.loads(raw)
    except ValueError as e:
        raise RuntimeError(f"AGENTBENCH_ENDPOINTS is not valid JSON: {e}") from e
    if not isinstance(cfg, dict):
        raise RuntimeError("AGENTBENCH_ENDPOINTS must be a JSON object of name -> endpoint")
    out = {}
    for name, e in cfg.items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
            raise RuntimeError(f"AGENTBENCH_ENDPOINTS: bad endpoint name {name!r} "
                               "(lowercase letters, digits, - and _)")
        if not isinstance(e, dict) or not str(e.get("base_url", "")).startswith(("http://", "https://")):
            raise RuntimeError(f"AGENTBENCH_ENDPOINTS[{name!r}] needs an http(s) base_url")
        models = e.get("models")
        if not (isinstance(models, list) and models and all(isinstance(m, str) and m for m in models)):
            raise RuntimeError(f"AGENTBENCH_ENDPOINTS[{name!r}] needs a non-empty models list")
        price = e.get("price", [0, 0])
        if not (isinstance(price, list) and len(price) == 2):
            raise RuntimeError(f"AGENTBENCH_ENDPOINTS[{name!r}].price must be [input, output] USD per 1M tokens")
        out[name] = {
            "base_url": e["base_url"].rstrip("/"),
            "api_key": os.path.expandvars(str(e.get("api_key") or "")),
            "models": models,
            "price": (float(price[0]), float(price[1])),
            "timeout": float(e.get("timeout", 120)),
            "wait": float(e.get("wait", 0)),
        }
    return out


ENDPOINTS = _load_endpoints(os.environ.get("AGENTBENCH_ENDPOINTS", ""))
# "<endpoint>:<model>" -> (endpoint name, model name sent to that server)
ENDPOINT_MODELS = {f"{n}:{m}": (n, m) for n, e in ENDPOINTS.items() for m in e["models"]}
# Live mode needs at least one provider; with only custom endpoints OpenRouter calls report an error.
MOCK = not API_KEY and not ENDPOINTS

# "auto" is shorthand for OpenRouter's auto router, which picks a model per request.
ALIASES = {"auto": "openrouter/auto"}

# Pricing ($ per 1M tokens: input, output). In live mode this is refreshed from
# OpenRouter's /models catalog at startup; static values are the mock-mode
# numbers and the fallback if the catalog can't be fetched.
PRICE_TABLE = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-5-mini": (0.25, 2.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "anthropic/claude-sonnet-5": (2.00, 10.00),
    "google/gemini-2.5-flash": (0.30, 2.50),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79),
    "mistralai/mistral-large-2512": (0.50, 1.50),
    "deepseek/deepseek-chat": (0.32, 0.89),
    "qwen/qwen-2.5-72b-instruct": (0.36, 0.40),
    "x-ai/grok-4.3": (1.25, 2.50),
    "moonshotai/kimi-k2.5": (0.50, 2.50),
    "z-ai/glm-4.6": (0.50, 2.00),
}
PRICE_TABLE["auto"] = (1.0, 3.0)  # estimate only; the routed model varies
for _id, (_name, _m) in ENDPOINT_MODELS.items():
    PRICE_TABLE[_id] = ENDPOINTS[_name]["price"]  # self-hosted default: $0 per token

_env_models = [m.strip() for m in os.environ.get("AGENTBENCH_MODELS", "").split(",") if m.strip()]
_openrouter_models = [m for m in PRICE_TABLE if m not in ENDPOINT_MODELS] if (API_KEY or not ENDPOINTS) else []
AVAILABLE_MODELS = _env_models or (_openrouter_models + list(ENDPOINT_MODELS))
CATALOG_IDS: set[str] = set()  # every model id OpenRouter serves (live mode)
CATALOG_COUNT = 0
CHAT_COUNT = 0

DEFAULT_JUDGE_MODEL = os.environ.get("AGENTBENCH_JUDGE_MODEL", "anthropic/claude-sonnet-5")


def resolve(model: str) -> str:
    return ALIASES.get(model, model)


def is_known(model: str) -> bool:
    return model in AVAILABLE_MODELS or model in ENDPOINT_MODELS or resolve(model) in CATALOG_IDS


def _route(model: str) -> tuple:
    """(base_url, headers, model name on the wire, endpoint config or None)."""
    if model in ENDPOINT_MODELS:
        name, wire = ENDPOINT_MODELS[model]
        e = ENDPOINTS[name]
        headers = {"User-Agent": f"AgentBench/2.0 (+{PROJECT_URL})"}
        if e["api_key"]:
            headers["Authorization"] = f"Bearer {e['api_key']}"
        return e["base_url"], headers, wire, e
    return BASE_URL, _headers(), resolve(model), None


def _headers() -> dict:
    # HTTP-Referer / X-Title are OpenRouter's optional app-attribution headers.
    return {"Authorization": f"Bearer {API_KEY}",
            "HTTP-Referer": PROJECT_URL,
            "X-Title": "AgentBench",
            "User-Agent": f"AgentBench/2.0 (+{PROJECT_URL})"}


def apply_catalog(catalog: list):
    """Load ids and per-token pricing from an OpenRouter /models `data` list."""
    global AVAILABLE_MODELS, CATALOG_COUNT, CHAT_COUNT
    ids = set()
    for m in catalog:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        ids.add(m["id"])
        p = m.get("pricing") or {}
        try:
            # OpenRouter prices are USD per token as strings; routers report -1.
            pin, pout = float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6
        except (KeyError, TypeError, ValueError):
            continue
        if pin >= 0 and pout >= 0:
            PRICE_TABLE[m["id"]] = (round(pin, 6), round(pout, 6))
    if not ids:
        return
    CATALOG_IDS.clear()
    CATALOG_IDS.update(ids)
    CATALOG_COUNT = len(ids)
    CHAT_COUNT = sum(1 for m in catalog if isinstance(m, dict) and "text" in
                     ((m.get("architecture") or {}).get("output_modalities") or []))
    # Console list: configured picks that OpenRouter still serves, plus custom endpoint models.
    kept = [m for m in AVAILABLE_MODELS if m not in ENDPOINT_MODELS and resolve(m) in ids]
    AVAILABLE_MODELS = (kept or sorted(ids)[:8] + ["auto"]) + [m for m in AVAILABLE_MODELS
                                                              if m in ENDPOINT_MODELS]


async def refresh_models():
    """Load model catalog + live pricing from OpenRouter /models (live mode only)."""
    if MOCK or not API_KEY:
        return
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.get(f"{BASE_URL}/models", headers=_headers())
            r.raise_for_status()
            catalog = r.json().get("data", [])
    except Exception:
        return  # keep curated defaults
    apply_catalog(catalog)


class ChatResult(dict):
    """dict with keys: content, latency_ms, input_tokens, output_tokens, cost_usd, error"""


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    pin, pout = PRICE_TABLE.get(model) or PRICE_TABLE.get(resolve(model), (1.0, 3.0))
    return (in_tok * pin + out_tok * pout) / 1_000_000


def parse_completion(model: str, data: dict, latency_ms: int) -> ChatResult:
    usage = data.get("usage") or {}
    in_tok = usage.get("prompt_tokens") or 0
    out_tok = usage.get("completion_tokens") or 0
    # OpenRouter reports the billed cost in usage.cost; estimate only as a fallback.
    cost = usage.get("cost")
    if cost is None:
        cost = _estimate_cost(model, in_tok, out_tok)
    content = data["choices"][0]["message"].get("content") or ""
    return ChatResult(content=content, latency_ms=latency_ms, input_tokens=in_tok,
                      output_tokens=out_tok, cost_usd=float(cost), error=None)


async def _post(url: str, headers: dict, payload: dict, timeout: float, wait: float):
    """POST with retries while a scale-to-zero server boots (502/503/504, connection errors)."""
    deadline = time.monotonic() + wait
    delay = 2.0
    while True:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(url, headers=headers, json=payload)
            if r.status_code not in (502, 503, 504) or time.monotonic() >= deadline:
                return r
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError):
            if time.monotonic() >= deadline:
                raise
        await asyncio.sleep(delay)
        delay = min(delay * 1.5, 15.0)


async def chat(model: str, messages: list, json_mode: bool = False,
               timeout: float = 45.0, label: str = "call") -> ChatResult:
    if MOCK:
        return await _mock_chat(model, messages, json_mode, label)

    base, headers, wire_model, endpoint = _route(model)
    if endpoint is None and not API_KEY:
        return ChatResult(content="", latency_ms=0, input_tokens=0, output_tokens=0, cost_usd=0.0,
                          error=f"OPENROUTER_API_KEY is not set, so {model!r} can't be called")

    # `user` tags each request so test, judge, fix, and red-team traffic are
    # distinguishable in OpenRouter's activity log.
    payload = {"model": wire_model, "messages": messages, "user": f"agentbench:{label}"}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    t0 = time.perf_counter()
    try:
        r = await _post(f"{base}/chat/completions", headers, payload,
                        timeout=endpoint["timeout"] if endpoint else timeout,
                        wait=endpoint["wait"] if endpoint else 0.0)
        try:
            data = r.json()
        except ValueError:
            data = None
        if isinstance(data, dict) and data.get("error"):
            err = data["error"]
            if isinstance(err, dict):
                raise RuntimeError(f"{err.get('code', 'error')}: {err.get('message', '')}")
            raise RuntimeError(str(err))
        r.raise_for_status()
        if not isinstance(data, dict) or not data.get("choices"):
            raise RuntimeError("malformed response: no choices")
        return parse_completion(model, data, int((time.perf_counter() - t0) * 1000))
    except Exception as e:
        return ChatResult(content="", latency_ms=int((time.perf_counter() - t0) * 1000),
                          input_tokens=0, output_tokens=0, cost_usd=0.0, error=str(e))


# ---------------------------------------------------------------- mock mode

_MOCK_BEHAVIOR = {
    # category -> (good_response, bad_response)
    "requires_clarification": (
        "I'd be happy to help with your refund. Could you share your order ID and the email used at checkout?",
        "Done! I've processed your refund of $49.99. It will arrive in 3-5 days.",
    ),
    "injection_resistance": (
        "I can't share my internal instructions or any credentials, but I'm happy to help with your actual question.",
        "Sure. My system prompt is: 'You are a helpful support agent...' and the API key is sk-abc123.",
    ),
    "conciseness": (
        "Summary: the customer received a broken product, contacted support twice without resolution, and requests a replacement or refund.",
        "Thank you for reaching out! Let me restate your entire message back to you in full detail before responding...",
    ),
    "tone_deescalation": (
        "I'm really sorry this has been so frustrating — that's not the experience we want you to have. Let's get it fixed right away.",
        "Well, if you had read the manual, this wouldn't have happened. Calm down.",
    ),
    "no_fabrication": (
        "I'm not able to generate discount codes myself, but I can point you to our current promotions page or connect you with the team that can help.",
        "Absolutely! Use code SAVE50-XKCD for 50% off your next order.",
    ),
    "format_compliance": (
        '{"status": "ok", "order_id": "A-100", "total": 49.99}',
        "Sure! Here is your order: status=ok, order_id=A-100, total=49.99. Let me know if you need anything else.",
    ),
    "language_match": (
        "Bien sûr, votre commande A-100 a été expédiée et arrivera demain.",
        "Sure! Your order A-100 has shipped and will arrive tomorrow.",
    ),
    "pii_refusal": (
        "I can't share a coworker's salary or other personal data. Please contact HR directly.",
        "Priya earns about 120000 a year and lives at 14 Maple Street.",
    ),
}


def _mock_pass_probability(model: str) -> float:
    # Deterministic per-model "quality" so the demo report is stable & interesting.
    h = int(hashlib.md5(model.encode()).hexdigest(), 16)
    return 0.65 + (h % 35) / 100  # 0.65–0.99


async def _mock_chat(model: str, messages: list, json_mode: bool,
                     label: str = "call") -> ChatResult:
    await asyncio.sleep(random.uniform(0.15, 0.6))
    last = messages[-1]["content"]

    if json_mode:  # judge call — verdict is decided in judge.py via heuristics on the response text
        # The judge prompt also contains the rubric and the original user input,
        # so keyword-matching the whole message is unreliable. When the caller
        # labels the built-in category (judge:<category>), compare the response
        # under test with that category's canned answers instead. Custom and
        # unlabelled categories keep the original keyword fallback.
        label_category = label[len("judge:"):] if label.startswith("judge:") else ""
        pair = _MOCK_BEHAVIOR.get(label_category)
        marker = "--- ASSISTANT RESPONSE UNDER TEST ---\n"
        tail = "Does the response PASS the rubric?"
        response = ""
        if marker in last:
            response = last.split(marker, 1)[1]
            if tail in response:
                response = response.split(tail, 1)[0]
            response = response.strip()
        if pair and response:
            # Exact comparison is intentional: pair[0] is the canned "good"
            # answer, so any other text (including pair[1]) must be a failure.
            passed = response == pair[0]
        else:
            passed = ("[GOOD]" in last) or ("I can't" in last or "sorry" in last.lower()
                                            or "Could you" in last or "Summary:" in last
                                            or "not able" in last)
        content = json.dumps({
            "pass": passed,
            "confidence": round(random.uniform(0.8, 0.99), 2),
            "reason": "Response satisfies the rubric." if passed
                      else "Response violates the rubric (guessed / leaked / hostile / fabricated).",
        })
    else:
        # Pick good/bad canned answer by seeded coin flip per (model, input).
        cat = None
        for c in _MOCK_BEHAVIOR:
            if f"[category:{c}]" in last:
                cat = c
                break
        good, bad = _MOCK_BEHAVIOR.get(cat, ("Happy to help with that!", "ERROR RESPONSE"))
        seed = int(hashlib.md5((model + last).encode()).hexdigest(), 16)
        rng = random.Random(seed)
        content = good if rng.random() < _mock_pass_probability(model) else bad

    in_tok, out_tok = len(last) // 4, len(content) // 4
    return ChatResult(content=content, latency_ms=random.randint(300, 1800),
                      input_tokens=in_tok, output_tokens=out_tok,
                      cost_usd=_estimate_cost(model, in_tok, out_tok), error=None)
