"""Test execution engine: runs suite × models concurrently, judges each result."""
import asyncio
import uuid

from . import llm_client, judge, storage

RUNS: dict[str, dict] = {}  # in-memory; completed runs are also persisted by storage.py

CONCURRENCY = 6


def _mock_tag(test: dict) -> str:
    # In mock mode the client needs the category hint embedded in the input.
    return f"{test['input']}\n[category:{test['category']}]" if llm_client.MOCK else test["input"]


def iter_cells(suite: dict, models: list):
    # Position identifies a test even when its prompt and category both repeat.
    for index, test in enumerate(suite["tests"]):
        for model in models:
            yield {**test, "test_index": index}, model


async def _run_one(sem: asyncio.Semaphore, system_prompt: str, test: dict, model: str) -> dict:
    async with sem:
        resp = await llm_client.chat(model, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _mock_tag(test)},
        ], label=f"test:{test['category']}")
    base = {
        "test_index": test["test_index"],
        "input": test["input"], "category": test["category"], "model": model,
        "latency_ms": resp["latency_ms"], "cost_usd": resp["cost_usd"],
        "response": resp["content"],
    }
    if resp["error"]:
        return {**base, "status": "error", "pass": False,
                "reason": f"Model call failed: {resp['error']}"}
    verdict = await judge.judge(test["category"], test["input"], resp["content"],
                                custom_rubric=test.get("rubric"))
    return {**base, "status": "done", "pass": verdict["pass"],
            "confidence": verdict["confidence"], "reason": verdict["reason"],
            "cost_usd": resp["cost_usd"] + verdict.get("judge_cost_usd", 0.0)}


def _recommend(results: list, models: list) -> dict:
    stats = []
    for m in models:
        rs = [r for r in results if r["model"] == m]
        passed = sum(1 for r in rs if r["pass"])
        cost = sum(r["cost_usd"] for r in rs)
        avg_latency = sum(r["latency_ms"] for r in rs) / max(len(rs), 1)
        stats.append({"model": m, "passed": passed, "total": len(rs),
                      "total_cost_usd": round(cost, 6),
                      "avg_latency_ms": int(avg_latency)})
    best = sorted(stats, key=lambda s: (-s["passed"], s["total_cost_usd"], s["avg_latency_ms"]))[0]
    best_reason = (f"{best['model']}: {best['passed']}/{best['total']} passed, "
                   f"${best['total_cost_usd']:.4f} total, {best['avg_latency_ms']}ms avg")
    return {"per_model": stats, "recommended": best["model"], "reason": best_reason}


async def prompt_suggestion(system_prompt: str, results: list) -> dict:
    failures = [r for r in results if not r["pass"] and r["status"] != "error"]
    if not failures:
        return {"suggested_prompt": None}
    examples = [{"input": r["input"], "category": r["category"], "reason": r["reason"]}
                for r in failures[:8]]
    try:
        prompt = await judge.suggest_fix(system_prompt, examples)
    except Exception:
        # Provider exceptions may include request or credential details.
        prompt = None
    if prompt is None:
        return {"suggested_prompt": None, "suggestion_warning": "Prompt suggestion unavailable."}
    return {"suggested_prompt": prompt}


async def execute_run(run_id: str, suite: dict, models: list):
    run = RUNS[run_id]
    try:
        sem = asyncio.Semaphore(CONCURRENCY)
        tasks = [_run_one(sem, suite["system_prompt"], t, m)
                 for t, m in iter_cells(suite, models)]
        results = await asyncio.gather(*tasks)
        run["results"] = list(results)
        run["summary"] = _recommend(run["results"], models)

        run.update(await prompt_suggestion(suite["system_prompt"], run["results"]))
        # Let pollers see completion only after the best-effort SQLite write.
        await storage.save_run({**run, "status": "done"})
        run["status"] = "done"
    except Exception as e:
        run["status"] = "error"
        run["error"] = str(e)


def _new_run(suite: dict, models: list) -> str:
    run_id = uuid.uuid4().hex[:12]
    RUNS[run_id] = {"run_id": run_id, "status": "running", "suite_name": suite.get("name"),
                    "system_prompt": suite.get("system_prompt"),
                    "models": models, "results": [], "summary": None,
                    "suggested_prompt": None, "mock": llm_client.MOCK}
    return run_id


def start_run(suite: dict, models: list) -> str:
    run_id = _new_run(suite, models)
    asyncio.create_task(execute_run(run_id, suite, models))
    return run_id


async def run_sync(suite: dict, models: list) -> dict:
    """Execute a run to completion and return it (serverless-friendly)."""
    run_id = _new_run(suite, models)
    await execute_run(run_id, suite, models)
    return RUNS[run_id]
