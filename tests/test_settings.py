from datetime import date

import pytest

from bist_harness import settings
from bist_harness.settings import (
    ConfigError,
    CostModel,
    LLMConfig,
    assert_not_after_freeze,
    load_llm_config,
    validate_thinking_level,
)


def test_freeze_date_and_windows_are_ordered():
    assert settings.DATA_FREEZE_DATE == date(2026, 10, 16)
    assert settings.TRAIN[1] < settings.VALIDATION[0] <= settings.VALIDATION[1] < settings.TEST[0]
    assert settings.TEST[1] == settings.DATA_FREEZE_DATE


def test_cost_model_round_trip_is_half_percent():
    costs = CostModel()
    assert costs.per_side == pytest.approx(0.0025)
    assert costs.round_trip == pytest.approx(0.005)


def test_minimal_thinking_level_rejected():
    with pytest.raises(ConfigError, match="minimal"):
        validate_thinking_level("minimal")
    with pytest.raises(ConfigError):
        LLMConfig(thinking_level="minimal")


def test_unknown_thinking_level_rejected():
    with pytest.raises(ConfigError):
        validate_thinking_level("turbo")


def test_load_llm_config_defaults(tmp_path, monkeypatch):
    for var in ("GEMINI_MODEL", "GEMINI_THINKING_LEVEL", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_llm_config(tmp_path / "missing.env")
    assert cfg.model == "gemini-3.8-flash"
    assert cfg.thinking_level == "low"
    assert cfg.api_key is None


def test_api_key_not_in_repr():
    assert "secret" not in repr(LLMConfig(api_key="secret"))


def test_after_freeze_rejected():
    assert assert_not_after_freeze(date(2026, 10, 16))
    with pytest.raises(ConfigError):
        assert_not_after_freeze(date(2026, 10, 17))
