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


def test_analysis_date_is_before_freeze_and_overridable(monkeypatch):
    monkeypatch.delenv("BIST_ANALYSIS_DATE", raising=False)
    assert settings.analysis_date() == date(2026, 9, 10) == settings.ANALYSIS_DATE
    assert settings.QA_DATA_START == date(2024, 1, 1)
    assert settings.ANALYSIS_DATE < settings.DATA_FREEZE_DATE
    monkeypatch.setenv("BIST_ANALYSIS_DATE", "2026-06-30")
    assert settings.analysis_date() == date(2026, 6, 30)
    monkeypatch.setenv("BIST_ANALYSIS_DATE", "2026-12-01")
    with pytest.raises(ConfigError, match="freeze"):
        settings.analysis_date()
    monkeypatch.setenv("BIST_ANALYSIS_DATE", "10.09.2026")
    with pytest.raises(ConfigError, match="YYYY-MM-DD"):
        settings.analysis_date()


def test_assert_not_after_analysis_date(monkeypatch):
    monkeypatch.delenv("BIST_ANALYSIS_DATE", raising=False)
    assert settings.assert_not_after_analysis_date(date(2026, 9, 10)) == date(2026, 9, 10)
    with pytest.raises(ConfigError, match="analysis date"):
        settings.assert_not_after_analysis_date(date(2026, 9, 11))
