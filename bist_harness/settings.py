"""Project-wide settings: freeze date, research windows, costs and LLM configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"

DATA_FREEZE_DATE = date(2026, 10, 16)

# Research windows (inclusive). Hypotheses may only be discovered on TRAIN.
PRICE_START = date(2020, 1, 2)
TRAIN = (date(2020, 1, 2), date(2023, 12, 31))
VALIDATION = (date(2024, 1, 1), date(2024, 12, 31))
TEST = (date(2025, 1, 1), DATA_FREEZE_DATE)
FUNDAMENTAL_START = date(2025, 1, 1)

ALLOWED_THINKING_LEVELS = ("low", "medium", "high")
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class ConfigError(ValueError):
    """Raised when settings are invalid."""


@dataclass(frozen=True)
class CostModel:
    """Per-side trading costs as fractions of traded value."""

    commission: float = 0.0015
    slippage: float = 0.0010

    @property
    def per_side(self) -> float:
        return self.commission + self.slippage

    @property
    def round_trip(self) -> float:
        return 2 * self.per_side


@dataclass(frozen=True)
class LLMConfig:
    model: str = DEFAULT_GEMINI_MODEL
    thinking_level: str = "low"
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        validate_thinking_level(self.thinking_level)
        if not self.model:
            raise ConfigError("GEMINI_MODEL must not be empty")


def validate_thinking_level(level: str) -> str:
    if level == "minimal":
        raise ConfigError("thinking level 'minimal' is not supported by the configured model")
    if level not in ALLOWED_THINKING_LEVELS:
        raise ConfigError(
            f"invalid thinking level {level!r}; expected one of {ALLOWED_THINKING_LEVELS}"
        )
    return level


def load_llm_config(env_file: Path | None = None) -> LLMConfig:
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    return LLMConfig(
        model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "low"),
        api_key=os.getenv("GEMINI_API_KEY") or None,
    )


def assert_not_after_freeze(day: date) -> date:
    if day > DATA_FREEZE_DATE:
        raise ConfigError(f"{day} is after data freeze date {DATA_FREEZE_DATE}")
    return day
