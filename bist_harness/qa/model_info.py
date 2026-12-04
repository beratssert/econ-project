"""Model identity for traces and the submission manifest."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import yaml

from bist_harness.settings import CONFIG_DIR, PROJECT_ROOT


def load_model_config(path: Path = CONFIG_DIR / "local_model.yaml",
                      adapter: str | None = None) -> dict:
    """Model config with the active adapter resolved into cfg["adapter"].

    Selection: the `adapter` argument, else env BIST_ADAPTER, else `active_adapter` in the
    YAML; the name must be a key of `adapters`. The chosen entry's `prompt_version` becomes the
    config's prompt version, so an adapter always runs with the prompt it was trained on.
    Without an `adapters` map the top-level `adapter` block is used unchanged."""
    cfg = yaml.safe_load(Path(path).read_text())
    adapters = cfg.get("adapters") or {}
    name = adapter or os.environ.get("BIST_ADAPTER") or cfg.get("active_adapter")
    if name is None:
        return cfg
    if name not in adapters:
        raise ValueError(f"unknown adapter {name!r}; expected one of {sorted(adapters)}")
    entry = dict(adapters[name])
    cfg["adapter_name"] = name
    if "prompt_version" in entry:
        cfg["prompt_version"] = entry.pop("prompt_version")
    cfg["adapter"] = entry
    return cfg


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_info(client, cfg: dict | None = None, adapter: bool = True) -> dict:
    """Name/version of the running model, its base and the adapter hash."""
    cfg = cfg or load_model_config()
    base = cfg["base_model"]
    adapter_path = PROJECT_ROOT / cfg["adapter"]["path"]
    described = client.describe() if hasattr(client, "describe") else {}
    return {
        "name": getattr(client, "model", None),
        "backend": described.get("backend", type(client).__name__),
        "base_model": base["name"], "base_revision": base.get("revision"),
        "base_source": base.get("source"),
        "adapter_path": cfg["adapter"]["path"] if adapter else None,
        "adapter_sha256": sha256_file(adapter_path) if adapter else None,
        "adapter_gguf_sha256": sha256_file(PROJECT_ROOT / cfg["adapter"]["gguf"])
        if adapter and cfg["adapter"].get("gguf") else None,
        "fine_tuned": adapter,
        "runtime": described,
    }
