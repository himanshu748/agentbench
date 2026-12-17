# Security Policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub private vulnerability reporting](https://github.com/himanshu748/agentbench/security/advisories/new),
not in public issues. Include steps to reproduce and the impact you expect. You should get a
response within a week.

## Running AgentBench safely

- AgentBench spends money on whatever OpenRouter key you configure. If you expose a server to
  people you don't trust, set `AGENTBENCH_RATE_LIMIT`, keep `AGENTBENCH_MAX_CELLS` low, and use an
  OpenRouter key with a [credit limit](https://openrouter.ai/settings/keys).
- Set `AGENTBENCH_API_TOKEN` on any server reachable from the internet. Without it the server
  has no authentication, so anyone who can reach it can spend your key; the Modal deployment
  refuses to start without one. The token is a single shared secret compared in constant time,
  sent as a bearer header or the `ab_token` cookie. Shared report links (`/r/<id>`) stay public,
  and reports contain system prompts and model responses, so don't share links to sensitive runs.
- If you use a self-hosted model server (`AGENTBENCH_ENDPOINTS`), give it its own API key.
- Never commit `.env`. In GitHub Actions pass the key as a secret
  (`openrouter-api-key: ${{ secrets.OPENROUTER_API_KEY }}`).
