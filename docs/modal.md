# Running AgentBench on Modal

[Modal](https://modal.com) gives AgentBench three things, and each is optional:

| | What | Why use Modal |
| --- | --- | --- |
| **Web app** (`deploy/modal/app.py`) | The console and API as a serverless web service | Scales to zero, so an idle deployment costs nothing. Reports persist on a Modal Volume. |
| **Open models** (`deploy/modal/vllm_server.py`) | An OpenAI-compatible vLLM server on a GPU | Benchmark open-weights models with your Modal credits instead of per-token fees. It can even act as the judge, so a whole run needs no OpenRouter key. |
| **Scheduled checks** (`check` in `deploy/modal/app.py`) | A cron job that re-runs suites and alerts on regressions | Catches provider-side model changes ("the bot got worse last week") with a linked report. |

> These files target the Modal Python SDK 1.7 and were validated by importing them under that
> version, but they have not been deployed in CI. If a deploy fails, open an issue with the output.

## 0. Prerequisites

```bash
pip install modal          # the Modal SDK needs Python 3.11+
modal setup                    # one-time login
```

## 1. Deploy the web app

```bash
modal secret create agentbench \
  OPENROUTER_API_KEY=sk-or-... \
  AGENTBENCH_API_TOKEN=$(openssl rand -hex 24)
modal deploy deploy/modal/app.py
```

`modal deploy` prints the URL of the `web` function. Open it; the console asks for the token
once and keeps it in a cookie. For the CLI and CI:

```bash
export AGENTBENCH_URL=https://<workspace>--agentbench-web.modal.run
export AGENTBENCH_TOKEN=<the token>
agentbench run suites/customer-support.yaml --models openai/gpt-4o-mini
```

Things to know:

- **A token is required.** The app refuses to start with model credentials but no
  `AGENTBENCH_API_TOKEN`, because the URL is public. Set `AGENTBENCH_ALLOW_PUBLIC=1` in the
  secret if you really want an open instance (and add `AGENTBENCH_RATE_LIMIT`).
- **One container.** Suites made in the console and in-flight runs live in memory, so the
  service is capped at one container. The work waits on models rather than computing, so one
  container handles many concurrent runs. Request timeout is 15 minutes.
- **Reports** are one JSON file each on the `agentbench-data` Volume (`AGENTBENCH_REPORTS_DIR`),
  which avoids several writers on one SQLite file, something Modal advises against.
  Shared `/r/<id>` links stay public; their ids are unguessable.

## 2. Benchmark open models on a Modal GPU

```bash
modal secret create agentbench-vllm VLLM_API_KEY=$(openssl rand -hex 24)
modal deploy deploy/modal/vllm_server.py
```

Defaults: `Qwen/Qwen2.5-7B-Instruct` on one `L40S`, 8k context, scales to zero after 10 idle
minutes. Change them at deploy time:

```bash
AGENTBENCH_VLLM_MODEL=meta-llama/Llama-3.1-8B-Instruct AGENTBENCH_VLLM_GPU=A100-40GB \
  modal deploy deploy/modal/vllm_server.py
```

Gated models need a Hugging Face token; add a `huggingface` secret to the `secrets` list.

Tell AgentBench where the server is (locally in `.env`, or in the `agentbench` Modal secret):

```bash
AGENTBENCH_ENDPOINTS='{"modal": {
  "base_url": "https://<printed-url>/v1",
  "api_key": "${VLLM_API_KEY}",
  "models": ["Qwen/Qwen2.5-7B-Instruct"],
  "wait": 900
}}'
VLLM_API_KEY=<the key>
```

The model then appears as `modal:Qwen/Qwen2.5-7B-Instruct` in the console (grouped under
"modal") and in the API and CLI, next to any OpenRouter models:

```bash
agentbench run customer-support --models modal:Qwen/Qwen2.5-7B-Instruct,openai/gpt-4o-mini
```

Endpoint settings: `base_url` and `models` are required. `api_key` may reference an
environment variable. `price` is `[input, output]` USD per 1M tokens (default `[0, 0]`, so
cost shows as $0; put your GPU cost per token here if you want comparisons). `timeout` is
per request in seconds (default 120). `wait` is how long to keep retrying while the GPU
container boots (default 0, meaning no retry).

**Cold starts.** A scaled-to-zero server answers `503` while its GPU container starts, which
can take several minutes for a large model. With `wait` set, AgentBench retries for that long
instead of recording error cells. To avoid the wait entirely, call `curl <url>/health` before
a run, or set `min_containers=1` in `vllm_server.py` while you work (this bills GPU time
continuously).

**A fully OpenRouter-free setup.** Leave `OPENROUTER_API_KEY` unset and point the judge at your
endpoint: `AGENTBENCH_JUDGE_MODEL=modal:Qwen/Qwen2.5-7B-Instruct`. A 7B judge is much weaker
than a frontier model, so treat the verdicts as a cheap first pass, not a gate.

The same `AGENTBENCH_ENDPOINTS` mechanism works for any OpenAI-compatible server (Ollama,
LM Studio, LiteLLM, another vLLM).

## 3. Scheduled drift checks

Pick the models and suites at deploy time and Modal runs them daily (06:00 UTC by default):

```bash
AGENTBENCH_SCHEDULE_MODELS=openai/gpt-4o-mini,anthropic/claude-haiku-4.5 \
AGENTBENCH_SCHEDULE_SUITES=customer-support,rag-assistant \
AGENTBENCH_SCHEDULE_CRON="0 6 * * *" \
modal deploy deploy/modal/app.py
```

Each run saves a shareable report and remembers how many tests each model passed. If a model
passes fewer tests than last time, or the best model falls below `AGENTBENCH_MIN_PASS_RATE`
(default 1.0), the job fails and posts to `AGENTBENCH_ALERT_WEBHOOK` (a Slack or Discord
webhook), linking the reports through `AGENTBENCH_PUBLIC_URL`. Put those three in the
`agentbench` secret:

```bash
modal secret create agentbench ... AGENTBENCH_ALERT_WEBHOOK=https://hooks.slack.com/... \
  AGENTBENCH_PUBLIC_URL=https://<workspace>--agentbench-web.modal.run --force
```

Run one check by hand with `modal run deploy/modal/app.py::check`. To check your own suites,
use paths to YAML files and add them to the image in `deploy/modal/app.py`
(`.add_local_dir("suites-mine", "/app/my-suites")`, then `my-suites/bot.yaml`).

The same checker runs anywhere: `python -m backend.scheduled` (exit code 1 on regression).

## Cost notes

- The web app and cron cost almost nothing when idle; model calls cost whatever OpenRouter
  charges for them, and `AGENTBENCH_MAX_CELLS` caps a single run.
- A GPU container bills while it is up, including the startup and the idle window
  (`AGENTBENCH_VLLM_SCALEDOWN_MINUTES`, default 10). Lower it if you run in short bursts.
- `modal app stop agentbench-vllm` shuts a deployment down; `modal volume delete` removes data.
