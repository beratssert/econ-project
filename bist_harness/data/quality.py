"""Price-history quality checks and daily price-limit (tavan/taban) flags."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from bist_harness.settings import DATA_FREEZE_DATE, PRICE_START

LIMIT_THRESHOLD = 0.095  # BIST daily limit is +/-10%; allow rounding of the limit price
JUMP_THRESHOLD = 0.20  # adjusted move beyond any normal daily limit -> data error suspicion
MIN_HISTORY = 250
LATE_START_DAYS = 30

HARD = "hard"
SOFT = "soft"


@dataclass
class Issue:
    code: str
    severity: str
    detail: str
    dates: list[str] = field(default_factory=list)


@dataclass
class PriceQualityReport:
    ticker: str
    rows: int
    first_date: date | None
    last_date: date | None
    coverage: float
    issues: list[Issue]

    @property
    def status(self) -> str:
        if any(i.severity == HARD for i in self.issues):
            return "BLOCK"
        return "WARN" if self.issues else "OK"

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}


def _dates(idx: pd.Index, limit: int = 10) -> list[str]:
    return [d.date().isoformat() for d in pd.DatetimeIndex(idx)[:limit]]


def flag_limit_days(df: pd.DataFrame, threshold: float = LIMIT_THRESHOLD) -> pd.DataFrame:
    """Flag limit-up/limit-down closes and opens.

    BIST adjusts the base price for corporate actions, so adjusted prices are used when
    `adj_close` is present; otherwise raw prices.
    """
    factor = (df["adj_close"] / df["close"]) if "adj_close" in df else 1.0
    close = df["close"] * factor
    open_ = df["open"] * factor
    prev_close = close.shift(1)
    close_ret = close / prev_close - 1
    open_ret = open_ / prev_close - 1
    return pd.DataFrame(
        {
            "limit_up_close": close_ret >= threshold,
            "limit_down_close": close_ret <= -threshold,
            "limit_up_open": open_ret >= threshold,
            "limit_down_open": open_ret <= -threshold,
        },
        index=df.index,
    )


def clean_price_history(
    df: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    jump_threshold: float = JUMP_THRESHOLD,
    max_gap_days: int = 3,
) -> pd.DataFrame:
    """Drop rows on non-sessions and repair suspected unadjusted corporate actions.

    Rows on dates the exchange calendar marks closed are removed (e.g. 2023-02-08, when all
    trades were cancelled after the earthquake). A move beyond `jump_threshold` that is not
    preceded by a multi-day closure cannot be a real price change under +/-10% daily limits,
    so it is treated as an unadjusted split/bonus issue: earlier adjusted closes are scaled by
    open_t / adj_prev_close so that day's return becomes open-to-close. Every action is
    recorded in `attrs['cleaning']`.
    """
    out = df.loc[df.index.isin(sessions)].copy()
    dropped = [d.date().isoformat() for d in df.index.difference(out.index)]
    repairs = []
    gap = pd.Series(out.index, index=out.index).diff().dt.days
    for _ in range(20):  # each pass repairs the latest remaining jump
        ret = out["adj_close"].pct_change()
        suspect = ret.abs().gt(jump_threshold) & gap.le(max_gap_days)
        if not suspect.any():
            break
        day = suspect[suspect].index[-1]
        pos = out.index.get_loc(day)
        open_adj = out["open"].iloc[pos] * out["adj_close"].iloc[pos] / out["close"].iloc[pos]
        factor = open_adj / out["adj_close"].iloc[pos - 1]
        out.iloc[:pos, out.columns.get_loc("adj_close")] *= factor
        repairs.append({"date": day.date().isoformat(), "factor": round(float(factor), 6),
                        "raw_return": round(float(ret.loc[day]), 6)})
    out.attrs = dict(df.attrs)
    out.attrs["cleaning"] = {"dropped_non_sessions": dropped, "corporate_action_repairs": repairs}
    return out


def check_price_history(
    df: pd.DataFrame,
    ticker: str,
    sessions: pd.DatetimeIndex | None = None,
    *,
    expected_symbol: str | None = None,
    min_history: int = MIN_HISTORY,
    expected_start: date = PRICE_START,
    freeze: date = DATA_FREEZE_DATE,
    stale_sessions: int = 5,
    max_missing_ratio: float = 0.05,
) -> PriceQualityReport:
    issues: list[Issue] = []
    if df is None or df.empty:
        return PriceQualityReport(ticker, 0, None, None, 0.0,
                                  [Issue("BROKEN_HISTORY", HARD, "no rows")])

    meta_symbol = df.attrs.get("metadata", {}).get("symbol")
    if expected_symbol and meta_symbol and meta_symbol != expected_symbol:
        issues.append(Issue("WRONG_TICKER", HARD, f"got {meta_symbol}, expected {expected_symbol}"))

    prices = df[["open", "high", "low", "close", "adj_close"]]
    bad = prices.le(0).any(axis=1) | prices.isna().any(axis=1)
    if bad.any():
        issues.append(Issue("NONPOSITIVE_OR_NAN_PRICE", HARD,
                            f"{int(bad.sum())} rows", _dates(df.index[bad])))

    incoherent = (df["high"] < df["low"]) | (df["close"] > df["high"] * 1.0001) | (
        df["close"] < df["low"] * 0.9999
    )
    if incoherent.any():
        issues.append(Issue("OHLC_INCONSISTENT", SOFT, f"{int(incoherent.sum())} rows",
                            _dates(df.index[incoherent])))

    adj_ret = df["adj_close"].pct_change()
    gap_days = pd.Series(df.index, index=df.index).diff().dt.days
    big = adj_ret.abs() > JUMP_THRESHOLD
    after_closure = big & (gap_days > 3)
    jumps = big & ~after_closure
    if jumps.any():
        issues.append(Issue("PRICE_JUMP", SOFT,
                            f"{int(jumps.sum())} adjusted moves beyond {JUMP_THRESHOLD:.0%}",
                            _dates(df.index[jumps])))
    if after_closure.any():
        issues.append(Issue("POST_CLOSURE_MOVE", SOFT,
                            "large move after a multi-day market closure",
                            _dates(df.index[after_closure])))
    repairs = df.attrs.get("cleaning", {}).get("corporate_action_repairs", [])
    if repairs:
        issues.append(Issue("REPAIRED_CORPORATE_ACTION", SOFT,
                            f"{len(repairs)} suspected unadjusted corporate actions repaired",
                            [r["date"] for r in repairs]))

    coverage = 1.0
    if sessions is not None:
        window = sessions[(sessions >= df.index.min()) & (sessions <= df.index.max())]
        missing = window.difference(df.index)
        extra = df.index.difference(sessions)
        coverage = 1 - len(missing) / max(len(window), 1)
        if len(missing):
            sev = HARD if len(missing) / max(len(window), 1) > max_missing_ratio else SOFT
            issues.append(Issue("MISSING_SESSIONS", sev, f"{len(missing)} sessions missing",
                                _dates(missing)))
        if len(extra):
            issues.append(Issue("NON_TRADING_DAY_ROWS", SOFT, f"{len(extra)} rows",
                                _dates(extra)))
        recent = sessions[sessions <= pd.Timestamp(freeze)]
        if len(recent) > stale_sessions and df.index.max() < recent[-stale_sessions]:
            issues.append(Issue("STALE_DATA", SOFT,
                                f"last row {df.index.max().date()} before freeze {freeze}"))

    flat = (df["close"].diff() == 0) & (df["volume"] == 0)
    run = flat.groupby((~flat).cumsum()).cumsum()
    if (run >= stale_sessions).any():
        issues.append(Issue("STALE_PRICES", SOFT,
                            f"{stale_sessions}+ identical closes with zero volume",
                            _dates(df.index[run >= stale_sessions])))

    if len(df) < min_history:
        issues.append(Issue("SHORT_HISTORY", SOFT,
                            f"{len(df)} rows < {min_history}; exclude from long-window tests"))
    if df.index.min() > pd.Timestamp(expected_start) + pd.Timedelta(days=LATE_START_DAYS):
        issues.append(Issue("LATE_START", SOFT,
                            f"history starts {df.index.min().date()}; possible listing or "
                            "ticker change"))

    return PriceQualityReport(
        ticker=ticker,
        rows=len(df),
        first_date=df.index.min().date(),
        last_date=df.index.max().date(),
        coverage=round(coverage, 4),
        issues=issues,
    )
