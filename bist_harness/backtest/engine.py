"""Event-driven long/flat portfolio backtest with t+1 execution.

Timing: a signal is formed at the close of day t from data known at t and executed at the
open of the next session (or the next close for the sensitivity run). Exit conditions are also
checked at the close and executed at the next session.

Exits (first that applies): fixed holding period, strategy exit signal, ATR stop
(close < entry price - stop_atr_mult x ATR known at the signal).

Portfolio: equal-weight slots, at most `max_positions` concurrent positions, no pyramiding,
same-day signals ranked by score then ticker; idle cash earns zero.

Price limits: a buy whose execution price opens at limit-up is not filled (skipped); a sell
whose execution price is at limit-down is deferred to the next fillable session, never dropped.

Costs: commission and slippage are charged on each side as a fraction of traded value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bist_harness.data.market import adjusted_ohlc
from bist_harness.data.quality import flag_limit_days
from bist_harness.indicators.core import atr
from bist_harness.settings import CostModel


class LookAheadError(RuntimeError):
    pass


@dataclass(frozen=True)
class BacktestConfig:
    holding_days: int = 5
    stop_atr_mult: float | None = 2.0
    max_positions: int = 5
    execution: str = "open"  # 'open' (default) or 'close' (sensitivity)
    costs: CostModel = field(default_factory=CostModel)
    atr_window: int = 14

    def __post_init__(self):
        if self.execution not in ("open", "close"):
            raise ValueError("execution must be 'open' or 'close'")
        if self.max_positions < 1 or self.holding_days < 1:
            raise ValueError("max_positions and holding_days must be >= 1")


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    log: pd.DataFrame
    open_positions: pd.DataFrame
    config: BacktestConfig
    n_signals: int


def validate_signals(signals: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Signals need date/ticker; optional `info_date` must not be after `date`."""
    for col in ("date", "ticker"):
        if col not in signals:
            raise ValueError(f"signals missing column {col}")
    sig = signals.copy()
    sig["date"] = pd.to_datetime(sig["date"])
    if "info_date" in sig:
        late = pd.to_datetime(sig["info_date"]) > sig["date"]
        if late.any():
            raise LookAheadError(f"{int(late.sum())} signals use information after their date")
    bad = ~sig["date"].isin(sessions)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} signals on non-trading dates")
    if "score" not in sig:
        sig["score"] = 0.0
    return sig


def check_signal_lookahead(signal_fn, data: pd.DataFrame, cut_points=None) -> None:
    """Signals for dates <= t must not change when data after t is removed."""
    full = signal_fn(data)
    cut_points = cut_points or [len(data) // 3, len(data) // 2, (2 * len(data)) // 3]
    for cut in cut_points:
        t = data.index[cut]
        part = signal_fn(data.iloc[: cut + 1])
        a = set(map(tuple, part[part["date"] <= t][["date", "ticker"]].values))
        b = set(map(tuple, full[full["date"] <= t][["date", "ticker"]].values))
        if a != b:
            raise LookAheadError(f"signals up to {t.date()} depend on later data")


def _prepare_prices(prices: dict[str, pd.DataFrame], window: int):
    adj, flags, atrs = {}, {}, {}
    for t, df in prices.items():
        px = adjusted_ohlc(df) if "adj_close" in df else df
        adj[t] = px
        flags[t] = flag_limit_days(df)
        atrs[t] = atr(px["high"], px["low"], px["close"], window)
    return adj, flags, atrs


def run_backtest(
    signals: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    config: BacktestConfig | None = None,
    exit_signals: pd.DataFrame | None = None,
    sessions: pd.DatetimeIndex | None = None,
) -> BacktestResult:
    cfg = config or BacktestConfig()
    sessions = sessions if sessions is not None else pd.DatetimeIndex(
        sorted(set().union(*[df.index for df in prices.values()])))
    sig = validate_signals(signals, sessions)
    sig = sig[sig["ticker"].isin(prices)]
    exits = set()
    if exit_signals is not None and len(exit_signals):
        exits = set(zip(pd.to_datetime(exit_signals["date"]), exit_signals["ticker"],
                        strict=True))
    adj, flags, atrs = _prepare_prices(prices, cfg.atr_window)
    per_side = cfg.costs.per_side
    field_ = cfg.execution
    limit_up_col = f"limit_up_{field_}"
    limit_down_col = f"limit_down_{field_}"

    by_date = {d: g.sort_values(["score", "ticker"], ascending=[False, True])
               for d, g in sig.groupby("date")}
    cash = 1.0
    positions: dict[str, dict] = {}
    pending_entries: list[dict] = []
    pending_exits: dict[str, dict] = {}
    last_close: dict[str, float] = {}
    trades, log, equity = [], [], []

    def price(t, d, col):
        df = adj[t]
        return float(df.at[d, col]) if d in df.index else None

    for i, d in enumerate(sessions):
        # 1) exits scheduled at the previous close
        for t in list(pending_exits):
            ex = pending_exits[t]
            px = price(t, d, field_)
            if px is None:
                ex["deferred"] += 1
                log.append({"date": d, "ticker": t, "event": "exit_deferred_no_price"})
                continue
            if bool(flags[t].at[d, limit_down_col]) if d in flags[t].index else False:
                ex["deferred"] += 1
                log.append({"date": d, "ticker": t, "event": "exit_deferred_limit_down"})
                continue
            pos = positions.pop(t)
            proceeds = pos["shares"] * px * (1 - per_side)
            cash += proceeds
            trades.append({
                "ticker": t, "signal_date": pos["signal_date"], "entry_date": pos["entry_date"],
                "entry_price": pos["entry_price"], "exit_signal_date": ex["signal_date"],
                "exit_date": d, "exit_price": px, "exit_reason": ex["reason"],
                "deferred_days": ex["deferred"], "cost_in": pos["cost"],
                "gross_ret": px / pos["entry_price"] - 1,
                "net_ret": proceeds / pos["cost"] - 1,
                "bars_held": i - pos["entry_bar"],
            })
            del pending_exits[t]

        # 2) entries scheduled at the previous close
        if pending_entries:
            equity_now = cash + sum(
                p["shares"] * (price(t, d, field_) or last_close.get(t, p["entry_price"]))
                for t, p in positions.items())
            slot_value = equity_now / cfg.max_positions
            for e in pending_entries:
                t = e["ticker"]
                if t in positions:
                    log.append({"date": d, "ticker": t, "event": "entry_skipped_already_held"})
                    continue
                if len(positions) >= cfg.max_positions:
                    log.append({"date": d, "ticker": t, "event": "entry_skipped_no_slot"})
                    continue
                px = price(t, d, field_)
                if px is None:
                    log.append({"date": d, "ticker": t, "event": "entry_skipped_no_price"})
                    continue
                if bool(flags[t].at[d, limit_up_col]):
                    log.append({"date": d, "ticker": t, "event": "entry_unfilled_limit_up"})
                    continue
                value = min(slot_value, cash)
                if value <= 1e-12:
                    log.append({"date": d, "ticker": t, "event": "entry_skipped_no_cash"})
                    continue
                shares = value / (px * (1 + per_side))
                cash -= value
                a = atrs[t].get(e["signal_date"], np.nan)
                positions[t] = {
                    "shares": shares, "entry_price": px, "entry_date": d, "entry_bar": i,
                    "signal_date": e["signal_date"], "cost": value,
                    "stop": px - cfg.stop_atr_mult * a if cfg.stop_atr_mult and pd.notna(a)
                    else None,
                }
                log.append({"date": d, "ticker": t, "event": "entry_filled"})
            pending_entries = []

        # 3) mark to market at the close
        for t in positions:
            c = price(t, d, "close")
            if c is not None:
                last_close[t] = c
        equity.append(cash + sum(p["shares"] * last_close.get(t, p["entry_price"])
                                 for t, p in positions.items()))

        # 4) exit conditions at the close -> next session
        for t, p in positions.items():
            if t in pending_exits:
                continue
            c = price(t, d, "close")
            reason = None
            if (d, t) in exits:
                reason = "exit_signal"
            elif c is not None and p["stop"] is not None and c < p["stop"]:
                reason = "stop"
            elif i - p["entry_bar"] + 1 >= cfg.holding_days:  # exit executes at bar entry+h
                reason = "holding_period"
            if reason:
                pending_exits[t] = {"signal_date": d, "reason": reason, "deferred": 0}

        # 5) new entry signals at the close -> next session
        if d in by_date and i + 1 < len(sessions):
            for row in by_date[d].itertuples():
                if row.ticker in positions or row.ticker in pending_exits:
                    continue
                pending_entries.append({"ticker": row.ticker, "signal_date": d,
                                        "score": row.score})

    eq = pd.Series(equity, index=sessions, name="equity")
    open_pos = pd.DataFrame([
        {"ticker": t, "entry_date": p["entry_date"], "entry_price": p["entry_price"],
         "last_close": last_close.get(t)} for t, p in positions.items()])
    return BacktestResult(
        equity=eq, returns=eq.pct_change().fillna(0.0), trades=pd.DataFrame(trades),
        log=pd.DataFrame(log, columns=["date", "ticker", "event"]), open_positions=open_pos,
        config=cfg, n_signals=len(sig),
    )
