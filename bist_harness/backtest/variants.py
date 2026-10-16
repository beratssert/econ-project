"""Previewable strategy space (assignment section 29): variants A-E.

Each variant adds one evidence layer to the previous one:
A technical only -> B + sector lag/leader state -> C + fundamental change -> D + macro context
-> E + verified news/speech context.

All variants run through the same backtest engine, costs and metrics. Variants A-D are compared
on one common window (priority fundamental subset, 2025-01-01 .. freeze), descriptively only:
the number of signals there is small, so no statistical superiority claim is made. Variant E
cannot be tested historically (news/speech were not collected point-in-time) and is labelled
forward/preview: it is shown for current analyses and logged going forward.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bist_harness.backtest.engine import BacktestConfig, run_backtest
from bist_harness.backtest.performance import calculate_performance

SignalFn = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    label: str
    evidence: str
    entry: SignalFn
    exit: SignalFn
    historical: bool = True


def _signals(frame: pd.DataFrame, mask: pd.Series, score: pd.Series) -> pd.DataFrame:
    sel = frame[mask.fillna(False).astype(bool)]
    return pd.DataFrame({"date": sel["date"].values, "ticker": sel["ticker"].values,
                         "score": score[mask.fillna(False).astype(bool)].values})


def technical_setup(f: pd.DataFrame) -> pd.Series:
    lower_reversal = (f["bb_pct_b"] <= 0.05) & (f["rsi"] <= 35) & (f["kama_state"] != "falling")
    flip = f["st_flip"] == 1
    return lower_reversal | flip


def technical_exit(f: pd.DataFrame) -> pd.Series:
    return (f["st_flip"] == -1) | (f["bb_pct_b"] >= 1.0)


def catch_up_setup(f: pd.DataFrame) -> pd.Series:
    laggard = (f["peer_rank_pct_20d"] <= 0.2) & (f["peer_median_ret_20d"] > 0)
    stabilizing = (f["kama_distance"] > 0) | (f["st_state"] == "bullish")
    return laggard & stabilizing & ~f["includes_self"].fillna(False).astype(bool)


def fundamentals_ok(f: pd.DataFrame) -> pd.Series:
    return f["fundamental_score"].notna() & (f["fundamental_score"] >= 0)


def macro_ok(f: pd.DataFrame) -> pd.Series:
    return ~f["macro_hard_risk"].fillna(True).astype(bool)


def context_ok(f: pd.DataFrame) -> pd.Series:
    """Variant E: no verified negative company news in the lookback (forward use only)."""
    return ~f.get("verified_negative_news", pd.Series(False, index=f.index)).fillna(False)


def sector_mask(f: pd.DataFrame) -> pd.Series:
    """B: technical setups outside sector leaders, plus sector catch-up candidates."""
    leader = f["peer_rank_pct_20d"] >= 0.8
    return (technical_setup(f) & ~leader.fillna(False)) | catch_up_setup(f)


def variant_masks(f: pd.DataFrame) -> dict[str, pd.Series]:
    """Nested from B on: each variant filters the previous one with one more evidence layer."""
    b = sector_mask(f)
    c = b & fundamentals_ok(f)
    d = c & macro_ok(f)
    return {"A": technical_setup(f), "B": b, "C": c, "D": d, "E": d & context_ok(f)}


def generate_strategy_variants() -> dict[str, VariantSpec]:
    def score(f):
        return -f["lag_score_20d"].fillna(0) + f["fundamental_score"].fillna(0)

    def make(name):
        if name == "A":
            return lambda f: _signals(f, variant_masks(f)["A"], -f["rsi"].fillna(50))
        return lambda f: _signals(f, variant_masks(f)[name], score(f))

    a, b, c, d, e = (make(n) for n in "ABCDE")

    def exit_fn(f):
        return _signals(f, technical_exit(f), pd.Series(0.0, index=f.index))

    return {
        "A": VariantSpec("A", "Technical Only",
                         "Trend, RSI/MACD, Bollinger, support/resistance, volume", a, exit_fn),
        "B": VariantSpec("B", "Technical + Sector Relative", "A + peer lag/leader state", b,
                         exit_fn),
        "C": VariantSpec("C", "Technical + Sector + Fundamental",
                         "B + quarterly financial quality/change", c, exit_fn),
        "D": VariantSpec("D", "Full Structured", "C + macro context", d, exit_fn),
        "E": VariantSpec("E", "Full Contextual", "D + verified news/speech context", e, exit_fn,
                         historical=False),
    }


def preview_strategies(
    frame: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    window: tuple,
    tickers: list[str] | None = None,
    variants: dict[str, VariantSpec] | None = None,
    config: BacktestConfig | None = None,
    benchmark_close: pd.Series | None = None,
    rf_daily: pd.Series | float = 0.0,
    buy_and_hold: pd.Series | None = None,
) -> pd.DataFrame:
    """Run every historical variant through identical rules; E is reported as preview."""
    variants = variants or generate_strategy_variants()
    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    f = frame[(frame["date"] >= lo) & (frame["date"] <= hi)]
    if tickers is not None:
        f = f[f["ticker"].isin(tickers)]
        prices = {t: p for t, p in prices.items() if t in tickers}
    prices = {t: p.loc[lo:hi] for t, p in prices.items()}
    sessions = pd.DatetimeIndex(sorted(set().union(*[p.index for p in prices.values()])))
    rows = []
    for name, spec in variants.items():
        if not spec.historical:
            rows.append({"variant": name, "label": spec.label, "evidence": spec.evidence,
                         "status": "forward_preview_only", "n_signals": np.nan})
            continue
        entries = spec.entry(f)
        exits = spec.exit(f)
        res = run_backtest(entries, prices, config, exit_signals=exits, sessions=sessions)
        perf = calculate_performance(res, benchmark_close, rf_daily, buy_and_hold)
        rows.append({"variant": name, "label": spec.label, "evidence": spec.evidence,
                     "status": "descriptive_backtest", "n_signals": res.n_signals, **perf})
    return pd.DataFrame(rows)


SIGNAL_COLUMNS = ["close", "rsi", "bb_pct_b", "kama_state", "kama_distance", "st_flip",
                  "st_state", "cloud_position"]


def build_signal_frame(
    indicators: dict[str, pd.DataFrame],
    sector_wide: pd.DataFrame,
    fundamental_scores: pd.DataFrame | None = None,
    macro_hard_risk: pd.Series | None = None,
) -> pd.DataFrame:
    """(date, ticker) rows with every input the variants need, all known at the close.

    `fundamental_scores`: point-in-time panel with date, ticker, fundamental_score.
    `macro_hard_risk`: boolean series by date from the macro context.
    """
    parts = []
    for t, ind in indicators.items():
        cols = [c for c in SIGNAL_COLUMNS if c in ind]
        part = ind[cols].copy()
        part["ticker"] = t
        parts.append(part.rename_axis("date").reset_index())
    frame = pd.concat(parts, ignore_index=True)
    sector_cols = ["date", "ticker", "lag_score_20d", "peer_rank_pct_20d",
                   "peer_median_ret_20d", "includes_self"]
    frame = frame.merge(sector_wide[[c for c in sector_cols if c in sector_wide]],
                        on=["date", "ticker"], how="left")
    if fundamental_scores is not None and len(fundamental_scores):
        frame = frame.merge(fundamental_scores[["date", "ticker", "fundamental_score"]],
                            on=["date", "ticker"], how="left")
    else:
        frame["fundamental_score"] = np.nan
    if macro_hard_risk is not None:
        frame["macro_hard_risk"] = frame["date"].map(macro_hard_risk)
    else:
        frame["macro_hard_risk"] = np.nan
    for col in ("lag_score_20d", "peer_rank_pct_20d", "peer_median_ret_20d"):
        if col not in frame:
            frame[col] = np.nan
    if "includes_self" not in frame:
        frame["includes_self"] = False
    return frame.sort_values(["date", "ticker"]).reset_index(drop=True)
