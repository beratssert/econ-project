"""Compact tool outputs for a small local model.

Tool outputs store returns and rates as fractions (0.0324). Small models make arithmetic slips
when converting them, so fraction fields are converted once, deterministically, into percent
fields with a `_pct` suffix (3.24). Long or purely technical fields are dropped and floats are
rounded. The model sees only this compact form, and the numeric verifier checks the answer
against exactly the numbers in it.
"""

from __future__ import annotations

import json
import math
from typing import Any

PCT_TOKENS = {
    "ret", "return", "gap", "rate", "mean", "median", "car", "rel", "raw", "strength", "margin",
    "share", "growth", "change", "chg", "roe", "roa", "drawdown", "excess", "lag", "pct",
    "trade", "vol", "cost",
}
NOT_TOKENS = {"correlation", "beta", "value", "cpi", "policy", "fed", "points", "p",
              "sharpe", "bars", "distance", "slope"}
NOT_PREFIXES = ("rsi", "atr", "kama", "macd", "bb_", "st_", "tenkan", "kijun", "cloud",
                "volume", "support", "resistance", "sma", "ev_ebitda", "net_debt_to_ebitda",
                "debt_to_equity", "current_ratio", "quick_ratio", "ocf_conversion")
NOT_EXACT = {"max", "min", "pe", "pb", "usd_try", "eur_try", "atr_pct", "close"}
DROP_KEYS = {
    "tail", "repairs", "version", "source", "freeze_date", "definitions", "signal_definition",
    "outcome_definition", "success_definition", "multiple_testing_note", "improvement_definition",
    "coverage_note", "causality_note", "note", "execution", "data_cutoff", "events",
    "zones", "observations", "dataset_periods", "source_url", "headline", "url",
}


# long lists of the scan tools: the model sees the first items (summaries stay complete);
# the full list stays in the trace's tool output
LIST_CAPS = {"event_list": 8, "trades": 6, "candidates": 10, "pivots": 30, "squeezes": 10,
             "ranking": 12}


def is_pct_key(key: str) -> bool:
    """True if a float under this key is a fraction to show as a percentage."""
    k = key.lower()
    tokens = set(k.split("_"))
    if k in NOT_EXACT or k.startswith(NOT_PREFIXES) or tokens & NOT_TOKENS:
        return False
    return bool(tokens & PCT_TOKENS)


def _round(x: float, digits: int) -> float | int:
    if math.isnan(x) or math.isinf(x):
        return None  # type: ignore[return-value]
    r = round(x, digits)
    return int(r) if r == int(r) and abs(r) < 1e12 and digits == 0 else r


def compact(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in DROP_KEYS:
                continue
            if isinstance(v, float) and is_pct_key(k):
                out[f"{k}_pct"] = _round(v * 100, 2)
            else:
                out[k] = compact(v, k)
        return out
    if isinstance(value, list):
        cap = LIST_CAPS.get(key)
        if cap is not None and len(value) > cap:
            return [compact(v, key) for v in value[:cap]] + [
                f"... {len(value) - cap} öğe daha (tam liste iz dosyasında)"]
        return [compact(v, key) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return _round(value, 4)
    return value


def compact_json(output: dict) -> str:
    return json.dumps(compact(output), ensure_ascii=False, separators=(",", ":"))


def numbers_in(obj: Any) -> list[float]:
    """Every numeric value in a (compacted) output, for the numeric verifier."""
    out: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(numbers_in(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(numbers_in(v))
    elif isinstance(obj, bool):
        return out
    elif isinstance(obj, (int, float)) and obj is not None and math.isfinite(obj):
        out.append(float(obj))
    return out
