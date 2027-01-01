"""Serve an open-weights model with vLLM on a Modal GPU, behind an OpenAI-compatible API.

Benchmark open models in AgentBench with your Modal credits instead of paying per token:

    modal secret create agentbench-vllm VLLM_API_KEY=$(openssl rand -hex 24)
    modal deploy deploy/modal/vllm_server.py

Pick the model and GPU at deploy time (defaults shown):

    AGENTBENCH_VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct AGENTBENCH_VLLM_GPU=L40S \\
    modal deploy deploy/modal/vllm_server.py

Then register the printed URL with AgentBench (see docs/modal.md):

    AGENTBENCH_ENDPOINTS='{"modal": {"base_url": "<url>/v1", "api_key": "${VLLM_API_KEY}",
        "models": ["Qwen/Qwen2.5-7B-Instruct"], "wait": 900}}'

The container scales to zero. A request that arrives while it is off gets a 503 from Modal
while the GPU container boots, which AgentBench retries for `wait` seconds.
"""
import os

import modal

MODEL_NAME = os.environ.get("AGENTBENCH_VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
MODEL_REVISION = os.environ.get("AGENTBENCH_VLLM_REVISION", "")
GPU = os.environ.get("AGENTBENCH_VLLM_GPU", "L40S")
MAX_MODEL_LEN = int(os.environ.get("AGENTBENCH_VLLM_MAX_LEN", "8192"))
SCALEDOWN_MINUTES = int(os.environ.get("AGENTBENCH_VLLM_SCALEDOWN_MINUTES", "10"))
PORT = 8000
MINUTES = 60

app = modal.App(os.environ.get("AGENTBENCH_VLLM_APP", "agentbench-vllm"))

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)


def build_command(model: str = MODEL_NAME, revision: str = MODEL_REVISION, api_key: str = "",
                  max_len: int = MAX_MODEL_LEN, port: int = PORT) -> list[str]:
    """The `vllm serve` command line. Kept separate so it can be tested without a GPU."""
    if not api_key:
        raise RuntimeError(
            "VLLM_API_KEY is not set. The endpoint is public at Modal's edge, so vLLM must enforce "
            "the key: modal secret create agentbench-vllm VLLM_API_KEY=$(openssl rand -hex 24)")
    cmd = ["vllm", "serve", model, "--served-model-name", model,
           "--host", "0.0.0.0", "--port", str(port),
           "--max-model-len", str(max_len), "--api-key", api_key]
    if revision:
        cmd += ["--revision", revision]
    return cmd


def redact(cmd: list[str]) -> str:
    out = list(cmd)
    for i, part in enumerate(out[:-1]):
        if part == "--api-key":
            out[i + 1] = "***"
    return " ".join(out)


# Modal's own auth is off (unauthenticated=True) so standard OpenAI clients work with a
# plain bearer token; vLLM enforces VLLM_API_KEY on every /v1 route.
@app.server(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name("agentbench-vllm")],
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    port=PORT,
    startup_timeout=15 * MINUTES,
    scaledown_window=SCALEDOWN_MINUTES * MINUTES,
    target_concurrency=32,
    unauthenticated=True,
)
class Server:
    @modal.enter()
    def start(self):
        import subprocess

        cmd = build_command(api_key=os.environ.get("VLLM_API_KEY", ""))
        print(redact(cmd))
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self):
        self.process.terminate()
