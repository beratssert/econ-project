import numpy as np
import pandas as pd
import pytest

from bist_harness.research import qa_scans as q


def make(close, rsi=None, bw=None, vol=None, factor=1.0):
    """Frame with hand-set indicators (bands = close * 1.1 / 0.9 unless set)."""
    idx = pd.bdate_range("2024-01-01", periods=len(close), name="date")
    c = pd.Series(close, index=idx, dtype=float)
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                       "adj_close": c, "raw_close": c / factor,
                       "volume": pd.Series(vol if vol is not None else [100.0] * len(c), index=idx),
                       "rsi": pd.Series(rsi if rsi is not None else [50.0] * len(c), index=idx),
                       "bb_mid": c, "bb_upper": c * 1.1, "bb_lower": c * 0.9})
    df["bb_bandwidth"] = pd.Series(bw if bw is not None else [0.2] * len(c), index=idx)
    df["bb_pct_b"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(20, min_periods=1).mean()
    return df


def test_frame_puts_prices_on_the_adjusted_basis():
    idx = pd.bdate_range("2024-01-01", periods=3, name="date")
    prices = pd.DataFrame({"open": [20.0] * 3, "high": [22.0] * 3, "low": [18.0] * 3,
                           "close": [20.0] * 3, "adj_close": [10.0] * 3, "volume": [1.0] * 3},
                          index=idx)
    ind = pd.DataFrame({c: [1.0] * 3 for c in ("rsi", "bb_mid", "bb_upper", "bb_lower",
                                                "bb_bandwidth", "bb_pct_b")}, index=idx)
    df = q.frame(prices, ind)
    assert df["close"].iloc[0] == 10.0 and df["high"].iloc[0] == 11.0
    assert df["raw_close"].iloc[0] == 20.0


def test_period_stats_drawdown_rally_and_benchmark():
    close = [100, 120, 90, 60, 66, 80, 75]
    df = make(close, rsi=[50, 70, 40, 20, 35, 60, 55])
    bench = pd.Series([100, 101, 102, 103, 104, 105, 110.0], index=df.index)
    out = q.period_stats(df, df.index[0], df.index[-1], bench)
    assert out["total_return"] == pytest.approx(-0.25)
    assert out["max_drawdown"] == pytest.approx(60 / 120 - 1)
    assert out["drawdown_peak_date"] == "2024-01-02" and out["drawdown_trough_date"] == "2024-01-04"
    assert out["rally_from_low"]["return"] == pytest.approx(80 / 60 - 1)
    assert out["rally_from_low"]["duration_sessions"] == 2
    assert out["at_high"]["rsi"] == 70
    assert out["benchmark"]["excess_return"] == pytest.approx(-0.25 - 0.10)


def test_rules_and_crosses():
    df = make([10] * 6, rsi=[45, 55, 60, 40, 29, 31])
    assert q.rules_mask(df, ["rsi_cross_above_50"]).tolist() == [False, True] + [False] * 4
    assert q.rules_mask(df, ["rsi_below_30"]).tolist() == [False] * 4 + [True, False]
    assert q.rules_mask(df, ["rsi_le_40", "rsi_ge_29"]).tolist() == \
        [False, False, False, True, True, True]
    with pytest.raises(ValueError, match="unknown rule"):
        q.rule_mask(df, "rsi_under_30")


def test_condition_scan_merges_days_and_measures_forward_returns():
    close = [100, 98, 97, 99, 101, 103, 104, 90, 95, 100, 102, 104]
    rsi = [50, 28, 25, 40, 50, 55, 50, 20, 45, 50, 52, 55]
    df = make(close, rsi=rsi)
    out = q.condition_scan(df, ["rsi_below_30"], df.index[0], df.index[-1], horizons=[2, 3],
                           segments=[{"name": "a", "start": "2024-01-01", "end": "2024-01-05"},
                                     {"name": "b", "start": "2024-01-08", "end": "2024-01-16"}])
    assert [e["date"] for e in out["event_list"]] == ["2024-01-02", "2024-01-10"]
    assert out["event_list"][0]["n_days"] == 2 and out["event_list"][0]["rsi_extreme"] == 25
    assert out["event_list"][0]["fwd_3d"]["ret"] == pytest.approx(101 / 98 - 1, abs=1e-5)
    assert out["summary"]["3d"]["n_success"] == 2
    assert [s["n_events"] for s in out["segments"]] == [1, 1]
    assert out["warning"].startswith("FEW_EVENTS")


def test_forward_window_past_the_data_is_incomplete():
    df = make([100, 90, 95], rsi=[50, 20, 40])
    out = q.condition_scan(df, ["rsi_below_30"], df.index[0], df.index[-1], horizons=[5])
    assert out["event_list"][0]["fwd_5d"] == {"ret": None, "max_up_ret": None, "max_down_ret": None,
                                          "complete": False}
    assert out["summary"]["5d"]["n_incomplete"] == 1


def test_rule_backtest_hold_days_costs_and_periods():
    close = [100, 100, 100, 110, 110, 110, 110, 100, 100, 100]
    rsi = [50, 20, 50, 50, 50, 50, 20, 50, 50, 50]
    df = make(close, rsi=rsi)
    periods = [{"name": "IS", "start": "2024-01-01", "end": "2024-01-05"},
               {"name": "OOS", "start": "2024-01-08", "end": "2024-01-12"}]
    out = q.rule_backtest(df, ["rsi_below_30"], periods, hold_days=2, cost_per_side=0.0)
    is_, oos = out["periods"]
    # signal 01-02 -> buy open 01-03 (100), sell open 01-05 (110)
    assert is_["trades"][0]["entry_date"] == "2024-01-03"
    assert is_["trades"][0]["exit_date"] == "2024-01-05"
    assert is_["total_return_net"] == pytest.approx(0.10)
    assert is_["buy_and_hold_return"] == pytest.approx(0.10)
    # signal 01-08 -> buy 01-09 (100), sell 01-11 (100)
    assert oos["n_trades"] == 1 and oos["total_return_net"] == pytest.approx(0.0)
    with_cost = q.rule_backtest(df, ["rsi_below_30"], periods[:1], hold_days=2,
                                cost_per_side=0.01)
    assert with_cost["periods"][0]["total_return_net"] == pytest.approx(0.99 * 1.1 * 0.99 - 1)
    assert is_["best_trade_share_of_log_return"] == pytest.approx(1.0)


def test_rule_backtest_exit_rule_trades_next_open():
    close = [100, 100, 102, 104, 103, 96, 95, 95]
    rsi = [40, 55, 60, 60, 60, 45, 40, 40]
    df = make(close, rsi=rsi)
    df["bb_mid"] = pd.Series([99, 99, 100, 101, 102, 99, 99, 99.0], index=df.index)
    out = q.rule_backtest(df, ["rsi_cross_above_50"],
                          [{"start": df.index[0], "end": df.index[-1]}],
                          exit_rules=["close_below_bb_mid"], cost_per_side=0.0)
    t = out["periods"][0]["trades"][0]
    assert (t["entry_date"], t["exit_date"], t["exit"]) == ("2024-01-03", "2024-01-09",
                                                            "exit_rule")
    assert t["gross_return"] == pytest.approx(95 / 102 - 1, abs=1e-5)
    with pytest.raises(ValueError, match="exit_rules and/or hold_days"):
        q.rule_backtest(df, ["rsi_above_50"], [{"start": df.index[0], "end": df.index[-1]}])


def test_squeeze_breakout_and_false_breakout():
    n = 40
    close = [100.0] * n
    bw = [0.2] * n
    for i in range(10, 14):
        bw[i] = 0.05  # squeeze
    close[15] = 120.0  # breakout up (above upper = 100 * 1.1 of the prior? use own band)
    df = make(close, bw=bw)
    df["bb_upper"], df["bb_lower"], df["bb_mid"] = 110.0, 90.0, 100.0
    df.loc[df.index[17], "close"] = 95.0  # back below the middle band -> false breakout
    out = q.squeeze_study(df, df.index[0], df.index[-1], pct=10, horizons=(5,))
    sq = out["squeezes"][0]
    assert (sq["start"], sq["sessions"]) == (q._iso(df.index[10]), 4)
    assert sq["breakout"]["direction"] == "up" and sq["breakout"]["false_breakout"] is True
    assert sq["breakout"]["follow_through_ret_5d"] == pytest.approx(100 / 120 - 1, abs=1e-5)


def test_bearish_rsi_divergence_needs_higher_price_and_lower_rsi():
    close = [100, 102, 104, 106, 110, 106, 104, 102, 100, 103, 106, 109, 112, 108, 105, 103,
             101, 100, 99, 98, 97]
    rsi = [50, 55, 60, 65, 75, 65, 60, 55, 50, 55, 60, 63, 68, 60, 55, 50, 48, 47, 46, 45, 44]
    df = make(close, rsi=rsi)
    out = q.rsi_divergence_scan(df, df.index[0], df.index[-1], pivot=3, min_gap=3,
                                horizons=(3,))
    assert out["n_candidates"] == 1
    c = out["candidates"][0]
    assert (c["pivot1_close"], c["pivot2_close"], c["pivot1_rsi"], c["pivot2_rsi"]) == \
        (110, 112, 75, 68)
    assert c["confirm_date"] == q._iso(df.index[15])
    rsi_up = list(rsi)
    rsi_up[12] = 80
    assert q.rsi_divergence_scan(make(close, rsi=rsi_up), df.index[0], df.index[-1],
                                 pivot=3, min_gap=3)["n_candidates"] == 0


def test_windows_need_two_sessions():
    df = make(list(np.linspace(100, 110, 5)))
    with pytest.raises(ValueError, match="fewer than two"):
        q.period_stats(df, "2030-01-01", "2030-02-01")


def test_moving_average_macd_and_supertrend_rules():
    df = make([10.0] * 5)
    df["sma_50"] = [9.0, 9.5, 10.5, 11.0, 10.0]
    df["sma_200"] = [10.0] * 5
    df["macd"], df["macd_signal"] = [-1.0, -0.5, 0.2, 0.3, -0.1], [0.0] * 5
    df["st_state"] = ["bearish", "bullish", "bullish", "bearish", "bullish"]
    assert q.rules_mask(df, ["sma_50_cross_above_sma_200"]).tolist() == \
        [False, False, True, False, False]
    assert q.rules_mask(df, ["macd_cross_above_macd_signal"]).tolist() == \
        [False, False, True, False, False]
    assert q.rules_mask(df, ["macd_above_0"]).tolist() == [False, False, True, True, False]
    assert q.rules_mask(df, ["supertrend_flip_up"]).tolist() == \
        [False, True, False, False, True]
    assert q.rules_mask(df, ["close_above_sma_200"]).tolist() == [False] * 5
