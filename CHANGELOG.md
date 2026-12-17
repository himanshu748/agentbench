# Changelog

## Unreleased

### Added
- **Modal deployment** (`deploy/modal/`, see [docs/modal.md](docs/modal.md)): the web app and API as a
  serverless service with reports on a Volume, a vLLM GPU server for open-weights models, and a
  cron job for scheduled drift checks.
- **Custom model endpoints**: `AGENTBENCH_ENDPOINTS` registers any OpenAI-compatible server
  (vLLM, Ollama, ...). Models are used as `<name>:<model>`, cost $0 unless you set a price, and
  `wait` retries `502/503/504` while a scale-to-zero server boots. A custom model can be the
  judge, so no OpenRouter key is needed.
- **API token auth**: `AGENTBENCH_API_TOKEN` protects `/api/*` (bearer header or cookie).
  The CLI reads `AGENTBENCH_TOKEN`, and the console asks for the token once.
- **Scheduled drift checks**: `python -m backend.scheduled` runs suites on models, compares pass
  counts with the previous run, and alerts a webhook on regressions or a failed pass-rate gate.
- `AGENTBENCH_REPORTS_DIR`: store each report as its own JSON file (safe on network volumes).

### Changed
- Calling an OpenRouter model without `OPENROUTER_API_KEY` now reports a clear error instead of
  an authentication failure.
- The console's model section no longer says "via OpenRouter", since models can come from custom endpoints.

## 2.0.0

The hosted demo is retired. AgentBench is now a self-hosted, open source project.

### Breaking
- **OpenRouter** is now the model provider. Set `OPENROUTER_API_KEY` for live model calls.
  Use `OPENROUTER_BASE_URL` to override the endpoint and `AGENTBENCH_JUDGE_MODEL`
  to choose the judge model. `auto` now maps to `openrouter/auto`.
- The CLI defaults to `http://localhost:8000` instead of the hosted demo.
- The GitHub Action runs the engine inside the job and needs an `openrouter-api-key` input
  (or `url` of your own server). Use `himanshu748/agentbench@v2`.
- Report storage moved from Supabase to a local SQLite file (`AGENTBENCH_DB`).
- Vercel deployment files removed. Python 3.10+ required.

### Added
- `agentbench run --local`: run the full engine in-process, no server needed.
- Any OpenRouter model id is accepted by the API and CLI; `AGENTBENCH_MODELS` sets the console list.
- Cost per cell uses the cost OpenRouter reports for each call.
- Dockerfile, `/api/health`, `.env.example`, test suite, CI, contributor docs.
- `AGENTBENCH_RATE_LIMIT` and `AGENTBENCH_MAX_CELLS` settings (rate limit off by default).

### Fixed
- `/api/fix-rerun` now validates models and respects the run size limit.
- Unknown model ids return a clear 400 instead of being silently dropped.

## 1.0.0

Initial release (July 2026).
