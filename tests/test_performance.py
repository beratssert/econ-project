import numpy as np
import pandas as pd
import pytest

from bist_harness.backtest.performance import (
    calculate_performance,
    daily_rf_from_policy,
    equal_weight_buy_and_hold,
    max_drawdown,
    sharpe_ratio,
)
from bist_harness.backtest.splits import label_period, standard_windows, walk_forward

IDX = pd.bdate_range("2025-01-02", periods=10)


def test_max_drawdown():
    eq = pd.Series([1.0, 1.2, 0.9, 1.1, 0.6, 1.3])
    assert max_drawdown(eq) == pytest.approx(0.6 / 1.2 - 1)


def test_sharpe_with_risk_free():
    rets = pd.Series([0.01, -0.005, 0.02, 0.0, 0.004])
    rf = 0.001
    expected = (rets - rf).mean() / (rets - rf).std() * np.sqrt(252)
    assert sharpe_ratio(rets, rf) == pytest.approx(expected)
    assert np.isnan(sharpe_ratio(pd.Series([0.001] * 5), 0.001))


def test_daily_rf_from_policy_step_series():
    policy = pd.Series([46.0, 43.0], index=pd.DatetimeIndex(["2025-04-18", "2025-07-25"]))
    sessions = pd.bdate_range("2025-07-23", periods=4)
    rf = daily_rf_from_policy(policy, sessions)
    assert rf.iloc[0] == pytest.approx(1.46 ** (1 / 252) - 1)
    assert rf.iloc[-1] == pytest.approx(1.43 ** (1 / 252) - 1)


def test_equal_weight_buy_and_hold():
    closes = {"A": pd.Series(np.linspace(10, 20, 10), index=IDX),
              "B": pd.Series(np.linspace(5, 5, 10), index=IDX)}
    bh = equal_weight_buy_and_hold(closes, IDX[0], IDX[-1])
    assert bh.iloc[-1] == pytest.approx((2.0 + 1.0) / 2)


def test_calculate_performance_and_benchmarks():
    equity = pd.Series(np.linspace(1.0, 1.1, 10), index=IDX)
    bench = pd.Series(np.linspace(100, 105, 10), index=IDX)
    trades = pd.DataFrame({"net_ret": [0.05, -0.01, 0.02]})
    perf = calculate_performance(equity, bench, 0.0, buy_and_hold=bench * 0 + 1, trades=trades)
    assert perf["cumulative_return"] == pytest.approx(0.10)
    assert perf["xu100_return"] == pytest.approx(0.05)
    assert perf["excess_vs_xu100"] == pytest.approx(0.05)
    assert perf["buy_and_hold_return"] == pytest.approx(0.0)
    assert perf["win_rate"] == pytest.approx(2 / 3)
    assert perf["max_drawdown"] == 0 and perf["few_trades_flag"]


def test_standard_windows_and_labels():
    w = standard_windows()
    assert w["train"][1] < w["validation"][0] < w["test"][0]
    labels = label_period(pd.DatetimeIndex(["2019-12-31", "2021-06-01", "2024-06-03",
                                            "2025-06-02"]))
    assert labels.tolist() == ["outside", "train", "validation", "test"]


def test_walk_forward_no_overlap_and_bounded():
    sessions = pd.bdate_range("2020-01-02", "2026-10-16")
    splits = walk_forward(sessions, 24, 6, 6)
    assert len(splits) >= 9
    for s in splits:
        assert s.train[1] < s.test[0]
        assert s.test[1] <= pd.Timestamp("2026-10-16")
    tests = [s.test for s in splits]
    for (_, a1), (b0, _) in zip(tests[:-1], tests[1:], strict=True):
        assert a1 < b0


def test_daily_rf_handles_duplicate_dates():
    policy = pd.Series([50.0, 47.5], index=pd.DatetimeIndex(["2025-01-02", "2025-01-02"]))
    rf = daily_rf_from_policy(policy, pd.bdate_range("2025-01-02", periods=2))
    assert rf.iloc[0] == pytest.approx(1.475 ** (1 / 252) - 1)
