import numpy as np
import pandas as pd
import pytest

from bist_harness.backtest.actions import Action, parse_action
from bist_harness.backtest.engine import (
    BacktestConfig,
    LookAheadError,
    check_signal_lookahead,
    run_backtest,
    validate_signals,
)
from bist_harness.settings import CostModel

IDX = pd.bdate_range("2025-01-06", periods=12)
NO_COST = CostModel(commission=0.0, slippage=0.0)


def flat_prices(open_=100.0, close=100.0, n=12, overrides=None):
    df = pd.DataFrame({"open": open_, "high": max(open_, close) + 1,
                       "low": min(open_, close) - 1, "close": close, "adj_close": close,
                       "volume": 1e6}, index=IDX[:n])
    for (day, col), val in (overrides or {}).items():
        df.loc[IDX[day], col] = val
        if col == "close":
            df.loc[IDX[day], "adj_close"] = val
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"] = df[["open", "close", "low"]].min(axis=1)
    return df


def sig(*rows):
    return pd.DataFrame([{"date": IDX[d], "ticker": t, "score": s} for d, t, s in rows])


def test_action_space_is_finite():
    assert parse_action("potential_catch_up_candidate") is Action.POTENTIAL_CATCH_UP_CANDIDATE
    with pytest.raises(ValueError):
        parse_action("STRONG_BUY")


def test_t_plus_one_open_execution_and_holding_period():
    prices = {"A": flat_prices(overrides={(1, "open"): 101.0, (6, "open"): 110.0})}
    res = run_backtest(sig((0, "A", 1)), prices,
                       BacktestConfig(holding_days=5, stop_atr_mult=None, costs=NO_COST))
    tr = res.trades.iloc[0]
    assert tr.signal_date == IDX[0] and tr.entry_date == IDX[1]  # next session open
    assert tr.entry_price == 101.0
    assert tr.exit_date == IDX[6] and tr.exit_reason == "holding_period"  # entry bar + 5
    assert tr.exit_price == 110.0
    assert tr.gross_ret == pytest.approx(110 / 101 - 1)


def test_close_execution_sensitivity():
    prices = {"A": flat_prices(overrides={(1, "close"): 102.0})}
    res = run_backtest(sig((0, "A", 1)), prices,
                       BacktestConfig(execution="close", stop_atr_mult=None, costs=NO_COST))
    tr = res.trades.iloc[0]
    assert tr.entry_date == IDX[1] and tr.entry_price == 102.0


def test_costs_are_charged_each_side():
    prices = {"A": flat_prices()}
    costs = CostModel(commission=0.0015, slippage=0.0010)
    res = run_backtest(sig((0, "A", 1)), prices,
                       BacktestConfig(stop_atr_mult=None, costs=costs))
    tr = res.trades.iloc[0]
    expected = (1 - 0.0025) / (1 + 0.0025) - 1  # flat price, cost both ways
    assert tr.net_ret == pytest.approx(expected)
    assert tr.gross_ret == 0
    # one slot = 1/5 of equity, so equity loses one fifth of the round-trip cost
    assert res.equity.iloc[-1] == pytest.approx(1 + 0.2 * expected)


def test_limit_up_open_entry_is_skipped():
    prices = {"A": flat_prices(overrides={(1, "open"): 110.0})}  # +10% vs prior close -> limit up
    res = run_backtest(sig((0, "A", 1)), prices, BacktestConfig(costs=NO_COST))
    assert res.trades.empty and res.open_positions.empty
    assert "entry_unfilled_limit_up" in set(res.log["event"])


def test_limit_down_exit_is_deferred_not_dropped():
    over = {(6, "open"): 90.0, (6, "close"): 90.0, (7, "open"): 81.0, (7, "close"): 81.0,
            (8, "open"): 80.0}
    for d in range(9, 12):
        over[(d, "close")] = 80.0
        over[(d, "open")] = 80.0
    over[(8, "close")] = 80.0
    prices = {"A": flat_prices(overrides=over)}
    res = run_backtest(sig((0, "A", 1)), prices,
                       BacktestConfig(holding_days=5, stop_atr_mult=None, costs=NO_COST))
    tr = res.trades.iloc[0]
    # scheduled for day 6 open (limit down vs day-5 close), then day 7 (limit down again)
    assert tr.exit_date == IDX[8] and tr.deferred_days == 2
    assert tr.exit_price == 80.0
    assert (res.log["event"] == "exit_deferred_limit_down").sum() == 2


def test_atr_stop_exit():
    over = {(3, "close"): 80.0}
    prices = {"A": flat_prices(overrides=over)}
    prices["A"].loc[:, "high"] = prices["A"][["open", "close"]].max(axis=1) + 1
    res = run_backtest(sig((0, "A", 1)), prices,
                       BacktestConfig(holding_days=10, stop_atr_mult=2.0, atr_window=1,
                                      costs=NO_COST))
    tr = res.trades.iloc[0]
    assert tr.exit_reason == "stop" and tr.exit_signal_date == IDX[3]
    assert tr.exit_date == IDX[4]


def test_strategy_exit_signal():
    prices = {"A": flat_prices()}
    exits = pd.DataFrame({"date": [IDX[2]], "ticker": ["A"]})
    res = run_backtest(sig((0, "A", 1)), prices,
                       BacktestConfig(holding_days=10, stop_atr_mult=None, costs=NO_COST),
                       exit_signals=exits)
    assert res.trades.iloc[0].exit_reason == "exit_signal"
    assert res.trades.iloc[0].exit_date == IDX[3]


def test_slot_limit_and_ranking():
    prices = {t: flat_prices() for t in "ABCDEFG"}
    signals = sig(*[(0, t, s) for t, s in zip("ABCDEFG", [1, 7, 3, 7, 5, 2, 6], strict=True)])
    res = run_backtest(signals, prices, BacktestConfig(max_positions=5, costs=NO_COST,
                                                       stop_atr_mult=None))
    held = set(res.trades["ticker"])
    assert held == {"B", "D", "G", "E", "C"}  # top-5 by score, ties by ticker
    assert (res.log["event"] == "entry_skipped_no_slot").sum() == 2


def test_no_pyramiding():
    prices = {"A": flat_prices()}
    res = run_backtest(sig((0, "A", 1), (1, "A", 1), (2, "A", 1)), prices,
                       BacktestConfig(holding_days=5, costs=NO_COST, stop_atr_mult=None))
    assert len(res.trades) == 1


def test_hand_checked_two_stock_portfolio():
    a = flat_prices(overrides={(1, "open"): 100.0, (3, "close"): 110.0, (4, "open"): 110.0,
                       (4, "close"): 110.0})
    for d in range(5, 12):
        a.loc[IDX[d], ["open", "close", "adj_close"]] = 110.0
    b = flat_prices(overrides={(1, "open"): 50.0, (4, "open"): 45.0})
    b.loc[IDX[1]:, ["open", "close", "adj_close"]] = 50.0
    b.loc[IDX[4]:, ["open", "close", "adj_close"]] = 45.0
    b["high"] = b[["open", "close"]].max(axis=1) + 0.5
    b["low"] = b[["open", "close"]].min(axis=1) - 0.5
    res = run_backtest(sig((0, "A", 2), (0, "B", 1)), {"A": a, "B": b},
                       BacktestConfig(holding_days=3, max_positions=2, stop_atr_mult=None,
                                      costs=NO_COST))
    # each gets 50% of equity at day-1 open; A +10%, B -10% -> equity back to 1.0
    trades = res.trades.set_index("ticker")
    assert trades.loc["A", "gross_ret"] == pytest.approx(0.10)
    assert trades.loc["B", "gross_ret"] == pytest.approx(-0.10)
    assert res.equity.iloc[-1] == pytest.approx(1.0)
    assert res.equity.loc[IDX[3]] == pytest.approx(0.5 * 1.10 + 0.5 * 1.0)


def test_info_date_after_signal_date_is_rejected():
    s = sig((0, "A", 1))
    s["info_date"] = IDX[1]
    with pytest.raises(LookAheadError):
        validate_signals(s, IDX)


def test_lookahead_check_catches_leaky_signal():
    df = flat_prices()
    df["close"] = np.linspace(100, 111, 12)

    def honest(data):
        up = data["close"].diff() > 0
        return pd.DataFrame({"date": data.index[up], "ticker": "A"})

    def leaky(data):
        up = data["close"].shift(-1) > data["close"]  # uses tomorrow's close
        return pd.DataFrame({"date": data.index[up], "ticker": "A"})

    check_signal_lookahead(honest, df)
    with pytest.raises(LookAheadError):
        check_signal_lookahead(leaky, df)


def test_signal_on_last_session_is_not_executed():
    res = run_backtest(sig((11, "A", 1)), {"A": flat_prices()}, BacktestConfig(costs=NO_COST))
    assert res.trades.empty and res.open_positions.empty
