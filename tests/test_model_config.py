import pytest

from bist_harness.qa import prompts
from bist_harness.qa.model_info import load_model_config

YAML = """
base_model: {name: b}
adapter: {path: old/a.safetensors, gguf: old/a.gguf}
active_adapter: v1
adapters:
  v1: {path: a1/m.safetensors, gguf: a1/a.gguf, prompt_version: qa-v1}
  v2: {path: a2/m.safetensors, gguf: a2/a.gguf, prompt_version: qa-v2}
"""


@pytest.fixture
def cfg_file(tmp_path, monkeypatch):
    monkeypatch.delenv("BIST_ADAPTER", raising=False)
    f = tmp_path / "local_model.yaml"
    f.write_text(YAML)
    return f


def test_active_adapter_from_yaml(cfg_file):
    cfg = load_model_config(cfg_file)
    assert cfg["adapter_name"] == "v1" and cfg["adapter"]["gguf"] == "a1/a.gguf"
    assert cfg["prompt_version"] == "qa-v1" and "prompt_version" not in cfg["adapter"]


def test_env_and_argument_select_the_adapter_and_its_prompt(cfg_file, monkeypatch):
    monkeypatch.setenv("BIST_ADAPTER", "v2")
    cfg = load_model_config(cfg_file)
    assert cfg["adapter"]["path"] == "a2/m.safetensors" and cfg["prompt_version"] == "qa-v2"
    assert load_model_config(cfg_file, adapter="v1")["prompt_version"] == "qa-v1"
    with pytest.raises(ValueError, match="unknown adapter"):
        load_model_config(cfg_file, adapter="v3")


def test_without_adapters_map_the_config_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("BIST_ADAPTER", raising=False)
    f = tmp_path / "m.yaml"
    f.write_text("adapter: {path: x}\n")
    assert load_model_config(f) == {"adapter": {"path": "x"}}


def test_repo_config_defaults_to_v1_and_env_switches_prompt(monkeypatch):
    monkeypatch.delenv("BIST_PROMPT_VERSION", raising=False)
    monkeypatch.delenv("BIST_ADAPTER", raising=False)
    assert prompts.prompt_version() == "qa-v1"
    monkeypatch.setenv("BIST_ADAPTER", "v2")
    assert prompts.prompt_version() == "qa-v2"
    assert load_model_config()["adapter"]["gguf"] == "finetune/adapter_v2/adapter.gguf"
