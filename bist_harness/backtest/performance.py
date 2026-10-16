"""Performance metrics for backtests and benchmarks.

Sharpe uses the TCMB policy rate as the risk-free rate (daily compounding over 252 sessions).
A strategy with few trades is flagged: a high return from a handful of events is not evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_harness.backtest.engine import BacktestResult

TRADING_DAYS = 252
MIN_TRADES = 30


def daily_rf_from_policy(policy_rate_pct: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return from an annual policy rate in percent (step series)."""
    rate = policy_rate_pct.sort_index()
    rate = rate[~rate.index.duplicated(keep="last")].reindex(sessions, method="ffill")
    return (1 + rate / 100) ** (1 / TRADING_DAYS) - 1


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def sharpe_ratio(returns: pd.Series, rf_daily: pd.Series | float = 0.0) -> float:
    excess = returns - (rf_daily.reindex(returns.index).fillna(0.0)
                        if isinstance(rf_daily, pd.Series) else rf_daily)
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def equal_weight_buy_and_hold(closes: dict[str, pd.Series], start, end) -> pd.Series:
    """Equal initial weights, no rebalancing; tickers without a start price are left out."""
    panel = pd.DataFrame(closes).sort_index().loc[start:end].ffill()
    first = panel.iloc[0]
    panel = panel.loc[:, first.notna()]
    return (panel / panel.iloc[0]).mean(axis=1)


def calculate_performance(
    result: BacktestResult | pd.Series,
    benchmark_close: pd.Series | None = None,
    rf_daily: pd.Series | float = 0.0,
    buy_and_hold: pd.Series | None = None,
    trades: pd.DataFrame | None = None,
) -> dict:
    equity = result.equity if isinstance(result, BacktestResult) else result
    trades = result.trades if isinstance(result, BacktestResult) else trades
    rets = equity.pct_change().fillna(0.0)
    n_days = len(equity)
    total = float(equity.iloc[-1] / equity.iloc[0] - 1)
    years = n_days / TRADING_DAYS
    out = {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "cumulative_return": total,
        "annualized_return": (1 + total) ** (1 / years) - 1 if years > 0 else np.nan,
        "annualized_vol": float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe_ratio(rets, rf_daily),
        "max_drawdown": max_drawdown(equity),
        "n_trades": 0 if trades is None or trades.empty else len(trades),
    }
    if trades is not None and not trades.empty:
        out["win_rate"] = float((trades["net_ret"] > 0).mean())
        out["avg_trade_net"] = float(trades["net_ret"].mean())
        out["median_trade_net"] = float(trades["net_ret"].median())
    else:
        out["win_rate"] = out["avg_trade_net"] = out["median_trade_net"] = np.nan
    out["few_trades_flag"] = out["n_trades"] < MIN_TRADES

    def _bench(series: pd.Series, name: str):
        s = series.reindex(equity.index).ffill().dropna()
        if len(s) < 2:
            return
        b_total = float(s.iloc[-1] / s.iloc[0] - 1)
        out[f"{name}_return"] = b_total
        out[f"{name}_max_drawdown"] = max_drawdown(s)
        out[f"{name}_sharpe"] = sharpe_ratio(s.pct_change().fillna(0.0), rf_daily)
        out[f"excess_vs_{name}"] = total - b_total

    if benchmark_close is not None:
        _bench(benchmark_close, "xu100")
    if buy_and_hold is not None:
        _bench(buy_and_hold, "buy_and_hold")
    return out
