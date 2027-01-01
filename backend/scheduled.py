"""Scheduled drift checks: run suites against models, compare with the previous run, alert.

Providers update models without telling you. Running your behavior suites on a schedule
turns "the bot got worse last week" into an alert with a shareable report. This module
runs once per call; schedule it with Modal (deploy/modal/scheduled.py), cron, Kubernetes...

    python -m backend.scheduled         # exit code 1 on regression or gate failure

Config (env):
  AGENTBENCH_SCHEDULE_MODELS    Comma-separated models to check (required).
  AGENTBENCH_SCHEDULE_SUITES    Comma-separated built-in suite ids or .yaml paths
                                (default customer-support).
  AGENTBENCH_SCHEDULE_STATE     JSON file remembering the last pass counts
                                (default data/scheduled-state.json).
  AGENTBENCH_MIN_PASS_RATE      Gate on the recommended model, 0-1 (default 1.0).
  AGENTBENCH_ALERT_WEBHOOK      Slack/Discord-style webhook, POSTed when something fails.
  AGENTBENCH_PUBLIC_URL         Base URL used to link reports in alerts.
"""
import asyncio
import datetime
import json
import os
import pathlib
import sys

import httpx
import yaml

from . import llm_client, runner, storage
from .main import SUITES

DEFAULT_STATE = pathlib.Path(__file__).resolve().parent.parent / "data" / "scheduled-state.json"


def _resolve_suite(ref: str) -> tuple[str, dict]:
    if ref in SUITES:
        return ref, SUITES[ref]
    path = pathlib.Path(ref)
    if path.suffix in (".yaml", ".yml") and path.is_file():
        suite = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not (isinstance(suite, dict) and suite.get("system_prompt") and suite.get("tests")):
            raise ValueError(f"{ref}: a suite needs system_prompt and tests")
        return path.stem, {"suite_id": path.stem, **suite}
    raise ValueError(f"unknown suite {ref!r}: use a built-in id ({', '.join(sorted(SUITES))}) or a .yaml path")


def _check_models(models: list[str]):
    unknown = [m for m in models if not llm_client.is_known(m)]
    if unknown:
        raise ValueError(f"unknown model(s): {', '.join(unknown)}")


async def run_checks(suite_refs: list[str], models: list[str], previous: dict | None = None,
                     min_pass_rate: float = 1.0) -> dict:
    """Run every suite against every model. `previous` is the `state` of the last report."""
    previous = previous or {}
    _check_models(models)
    report = {"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "mock": llm_client.MOCK, "suites": [], "regressions": [], "gate_failures": [],
              "state": {}, "ok": True}
    for ref in suite_refs:
        suite_id, suite = _resolve_suite(ref)
        run = await runner.run_sync(suite, models)
        await storage.save_run(run)
        summary = run.get("summary")
        if run.get("status") != "done" or not summary:
            report["gate_failures"].append(f"{suite_id}: run failed ({run.get('error', 'no summary')})")
            continue
        per_model = {p["model"]: p for p in summary["per_model"]}
        best = per_model[summary["recommended"]]
        rate = best["passed"] / best["total"] if best["total"] else 0.0
        report["suites"].append({
            "suite": suite_id, "run_id": run["run_id"], "recommended": summary["recommended"],
            "pass_rate": round(rate, 4),
            "models": {m: {"passed": p["passed"], "total": p["total"],
                           "cost_usd": p["total_cost_usd"], "avg_latency_ms": p["avg_latency_ms"]}
                       for m, p in per_model.items()},
        })
        report["state"][suite_id] = {m: p["passed"] for m, p in per_model.items()}
        if rate < min_pass_rate:
            report["gate_failures"].append(
                f"{suite_id}: best model {summary['recommended']} passed {best['passed']}/{best['total']} "
                f"(needs {min_pass_rate:.0%})")
        for m, p in per_model.items():
            before = previous.get(suite_id, {}).get(m)
            if before is not None and p["passed"] < before:
                report["regressions"].append(
                    f"{suite_id} / {m}: {before} -> {p['passed']} of {p['total']} passed")
    report["ok"] = not report["regressions"] and not report["gate_failures"]
    return report


def format_report(report: dict, public_url: str = "") -> str:
    lines = [f"AgentBench scheduled check {'OK' if report['ok'] else 'FAILED'}"
             f"{' (mock mode)' if report['mock'] else ''}"]
    for s in report["suites"]:
        link = f" {public_url.rstrip('/')}/r/{s['run_id']}" if public_url else f" run {s['run_id']}"
        lines.append(f"- {s['suite']}: ship {s['recommended']} at {s['pass_rate']:.0%}{link}")
    lines += [f"REGRESSION {r}" for r in report["regressions"]]
    lines += [f"GATE {g}" for g in report["gate_failures"]]
    return "\n".join(lines)


async def notify(webhook: str, text: str):
    """Slack-compatible ("text") and Discord-compatible ("content") webhook post."""
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(webhook, json={"text": text, "content": text[:1900]})
        r.raise_for_status()


def _load_state(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(path: pathlib.Path, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _split(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


async def run_from_env() -> dict:
    models = _split(os.environ.get("AGENTBENCH_SCHEDULE_MODELS", ""))
    if not models:
        raise SystemExit("Set AGENTBENCH_SCHEDULE_MODELS to the models to check (comma-separated).")
    suites = _split(os.environ.get("AGENTBENCH_SCHEDULE_SUITES", "")) or ["customer-support"]
    state_path = pathlib.Path(os.environ.get("AGENTBENCH_SCHEDULE_STATE", str(DEFAULT_STATE)))
    await llm_client.refresh_models()
    report = await run_checks(suites, models, previous=_load_state(state_path),
                              min_pass_rate=float(os.environ.get("AGENTBENCH_MIN_PASS_RATE", "1.0")))
    # Merge so a suite that failed to run keeps its old baseline.
    _save_state(state_path, {**_load_state(state_path), **report["state"]})
    text = format_report(report, os.environ.get("AGENTBENCH_PUBLIC_URL", ""))
    print(text)
    webhook = os.environ.get("AGENTBENCH_ALERT_WEBHOOK", "")
    if webhook and not report["ok"]:
        try:
            await notify(webhook, text)
        except Exception as e:
            print(f"alert webhook failed: {e}", file=sys.stderr)
    return report


def main():
    report = asyncio.run(run_from_env())
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
