import importlib.util
import pathlib

import pytest

pytest.importorskip("modal")

DEPLOY = pathlib.Path(__file__).resolve().parent.parent / "deploy" / "modal"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"deploy_modal_{name}", DEPLOY / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # Modal validates decorator arguments while the module imports
    return mod


@pytest.fixture(scope="module")
def web():
    return _load("app")


@pytest.fixture(scope="module")
def vllm():
    return _load("vllm_server")


def test_web_app_defines_web_and_check_functions(web):
    assert callable(web.web) or hasattr(web.web, "get_web_url")
    assert hasattr(web, "check")
    assert web.app.name == "agentbench"


def test_deployment_refuses_funded_keys_without_a_token(web):
    with pytest.raises(RuntimeError, match="AGENTBENCH_API_TOKEN"):
        web.check_deployment({"OPENROUTER_API_KEY": "sk-or-x"})
    with pytest.raises(RuntimeError, match="AGENTBENCH_API_TOKEN"):
        web.check_deployment({"AGENTBENCH_ENDPOINTS": "{}"})


@pytest.mark.parametrize("env", [
    {"OPENROUTER_API_KEY": "sk-or-x", "AGENTBENCH_API_TOKEN": "t"},
    {"OPENROUTER_API_KEY": "sk-or-x", "AGENTBENCH_ALLOW_PUBLIC": "1"},
    {},  # mock mode spends nothing
])
def test_deployment_allows_token_explicit_opt_out_or_mock_mode(web, env):
    web.check_deployment(env)


def test_wire_volume_sets_storage_hooks(web):
    class FakeStorage:
        AFTER_SAVE = ON_MISS = None

    web._wire_volume(FakeStorage)
    assert callable(FakeStorage.AFTER_SAVE) and callable(FakeStorage.ON_MISS)


def test_vllm_command_enforces_the_api_key(vllm):
    cmd = vllm.build_command(model="m/x", api_key="k3y", max_len=4096)
    assert cmd[:3] == ["vllm", "serve", "m/x"]
    assert cmd[cmd.index("--api-key") + 1] == "k3y"
    assert cmd[cmd.index("--served-model-name") + 1] == "m/x"
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"
    assert "--revision" not in cmd
    assert "--revision" in vllm.build_command(model="m/x", revision="abc", api_key="k3y")
    with pytest.raises(RuntimeError, match="VLLM_API_KEY"):
        vllm.build_command(api_key="")


def test_vllm_log_line_never_contains_the_key(vllm):
    line = vllm.redact(vllm.build_command(model="m/x", api_key="k3y"))
    assert "k3y" not in line and "--api-key ***" in line
