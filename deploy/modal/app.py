"""AgentBench on Modal: the web app and API, plus an optional scheduled drift check.

One-time setup (needs the Modal CLI, `pip install modal && modal setup`):

    modal secret create agentbench \\
        OPENROUTER_API_KEY=sk-or-... \\
        AGENTBENCH_API_TOKEN=$(openssl rand -hex 24)
    modal deploy deploy/modal/app.py

`modal deploy` prints the web URL. Open it, enter the token when the console asks, or pass
it to the CLI: AGENTBENCH_URL=<url> AGENTBENCH_TOKEN=<token> agentbench run ...

Scheduled drift checks (optional): set the models at deploy time and Modal runs them on a cron:

    AGENTBENCH_SCHEDULE_MODELS=openai/gpt-4o-mini,anthropic/claude-haiku-4.5 \\
    AGENTBENCH_SCHEDULE_SUITES=customer-support \\
    modal deploy deploy/modal/app.py

Run one check by hand with `modal run deploy/modal/app.py::check`. See docs/modal.md.
"""
import os
import pathlib

import modal

ROOT = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = "/app"
DATA_DIR = "/data"

# Read when this file is imported: on your machine at deploy time, and again in the container,
# where the same values are set through `env=` below.
SCHEDULE_MODELS = os.environ.get("AGENTBENCH_SCHEDULE_MODELS", "")
SCHEDULE_CRON = os.environ.get("AGENTBENCH_SCHEDULE_CRON", "0 6 * * *")
_SCHEDULE_ENV = {k: os.environ[k] for k in (
    "AGENTBENCH_SCHEDULE_MODELS", "AGENTBENCH_SCHEDULE_SUITES", "AGENTBENCH_MIN_PASS_RATE",
    "AGENTBENCH_PUBLIC_URL") if os.environ.get(k)}

app = modal.App(os.environ.get("AGENTBENCH_MODAL_APP", "agentbench"))

secret = modal.Secret.from_name("agentbench")
data = modal.Volume.from_name("agentbench-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({
        "PYTHONPATH": APP_DIR,
        "AGENTBENCH_REPORTS_DIR": f"{DATA_DIR}/reports",
        "AGENTBENCH_SCHEDULE_STATE": f"{DATA_DIR}/scheduled-state.json",
    })
    # Local files last, so changing code doesn't rebuild the dependency layers.
    .add_local_dir(ROOT / "backend", f"{APP_DIR}/backend", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(ROOT / "frontend", f"{APP_DIR}/frontend")
    .add_local_dir(ROOT / "suites", f"{APP_DIR}/suites")
)


def check_deployment(env=os.environ):
    """Refuse to serve a funded key to the whole internet without a token."""
    funded = env.get("OPENROUTER_API_KEY") or env.get("AGENTBENCH_ENDPOINTS")
    if funded and not env.get("AGENTBENCH_API_TOKEN") and env.get("AGENTBENCH_ALLOW_PUBLIC") != "1":
        raise RuntimeError(
            "Refusing to start: this deployment has model credentials but no AGENTBENCH_API_TOKEN, "
            "so anyone with the URL could spend them. Add a token to the 'agentbench' Modal secret "
            "(modal secret create agentbench ... AGENTBENCH_API_TOKEN=$(openssl rand -hex 24) --force), "
            "or set AGENTBENCH_ALLOW_PUBLIC=1 to serve it openly on purpose.")


def _wire_volume(storage):
    """Persist reports to the volume and pick up reports another container wrote."""
    def commit():
        data.commit()

    def reload():
        try:
            data.reload()
        except Exception:
            pass  # reload fails while files are open; the next miss retries

    storage.AFTER_SAVE = commit
    storage.ON_MISS = reload


# One container on purpose: suites created in the console and in-flight runs live in memory,
# so every request has to reach the same process. The work is I/O-bound (waiting on models),
# so a single container handles many concurrent runs.
@app.function(image=image, secrets=[secret], volumes={DATA_DIR: data},
              min_containers=0, max_containers=1, scaledown_window=300, timeout=900)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def web():
    check_deployment()
    from backend import storage
    from backend.main import app as fastapi_app

    _wire_volume(storage)
    return fastapi_app


@app.function(image=image, secrets=[secret], volumes={DATA_DIR: data}, env=_SCHEDULE_ENV,
              schedule=modal.Cron(SCHEDULE_CRON) if SCHEDULE_MODELS else None, timeout=3600)
def check():
    """Run the scheduled suites, compare with the last run, and alert on regressions."""
    from backend import scheduled, storage

    _wire_volume(storage)
    try:
        scheduled.main()
    except SystemExit as e:
        data.commit()
        if e.code:
            raise RuntimeError("scheduled check found regressions or failed the gate; see logs") from None
    else:
        data.commit()
