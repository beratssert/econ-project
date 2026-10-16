import numpy as np
import pandas as pd
import pytest
from conftest import assert_truncation_invariant, make_ohlcv

from bist_harness.data.macro import assign_available_from
from bist_harness.features.engineering import (
    attach_calendar,
    macro_feature_panel,
    price_features,
    rolling_event_count,
    sector_relative_features,
    wide_sector_features,
)
from bist_harness.features.registry import feature_table
from bist_harness.indicators.registry import calculate_indicators
from bist_harness.universe import TIER_INDEX, TIER_NONE, TIER_SECTOR, PeerGroup


def test_price_features_values():
    df = make_ohlcv(100)
    f = price_features(df)
    c = df["adj_close"]
    assert f["ret_5d"].iloc[-1] == pytest.approx(c.iloc[-1] / c.iloc[-6] - 1)
    assert f["ret_1d"].iloc[:1].isna().all()
    assert f["vol_20d_ann"].iloc[:20].isna().all()


def test_streaks():
    idx = pd.bdate_range("2025-01-06", periods=6)
    close = pd.Series([10, 9, 8, 7, 8, 7.0], index=idx)
    df = pd.DataFrame({"close": close, "adj_close": close, "volume": 1.0})
    f = price_features(df)
    assert f["down_streak"].tolist() == [0, 1, 2, 3, 0, 1]
    assert f["up_streak"].tolist() == [0, 0, 0, 0, 1, 0]


def _closes():
    idx = pd.bdate_range("2025-01-02", periods=30)
    base = np.arange(30, dtype=float)
    return {
        "A": pd.Series(100 + base * 1.0, index=idx),   # strongest
        "B": pd.Series(100 + base * 0.5, index=idx),
        "C": pd.Series(100 + base * 0.2, index=idx),
        "D": pd.Series(100 - base * 0.1, index=idx),   # laggard
    }, idx


def test_leave_one_out_lag_score():
    closes, idx = _closes()
    groups = {"D": PeerGroup("D", TIER_SECTOR, ("A", "B", "C"), None, False, "high")}
    long = sector_relative_features(closes, groups, windows=(5,))
    row = long[(long.ticker == "D") & (long.date == idx[-1])].iloc[0]
    rets = {k: v.iloc[-1] / v.iloc[-6] - 1 for k, v in closes.items()}
    expected_median = np.median([rets["A"], rets["B"], rets["C"]])
    assert row.peer_median_ret == pytest.approx(expected_median)
    assert row.lag_score == pytest.approx(rets["D"] - expected_median)
    assert row.peer_rank_pct == 0.0 and row.n_peers == 3
    assert not row.includes_self


def test_index_tier_and_no_peer_tier():
    closes, idx = _closes()
    index = pd.Series(np.linspace(100, 110, 30), index=idx)
    groups = {
        "A": PeerGroup("A", TIER_INDEX, (), "XS.IS", True, "low"),
        "B": PeerGroup("B", TIER_NONE, (), None, False, "none"),
    }
    long = sector_relative_features(closes, groups, windows=(5,),
                                    index_closes={"XS.IS": index})
    a = long[(long.ticker == "A")].iloc[-1]
    assert a.includes_self and a.peer_median_ret == pytest.approx(
        index.iloc[-1] / index.iloc[-6] - 1)
    b = long[(long.ticker == "B")].iloc[-1]
    assert np.isnan(b.lag_score) and b.n_peers == 0


def test_benchmark_relative_and_wide_pivot():
    closes, idx = _closes()
    bench = pd.Series(np.linspace(100, 103, 30), index=idx)
    groups = {"D": PeerGroup("D", TIER_SECTOR, ("A", "B", "C"), None, False, "high")}
    long = sector_relative_features(closes, groups, benchmark=bench, windows=(5, 10))
    wide = wide_sector_features(long)
    assert {"lag_score_5d", "lag_score_10d", "rel_benchmark_5d", "peer_tier"} <= set(wide.columns)
    last = wide[wide.date == idx[-1]].iloc[0]
    assert last.rel_benchmark_5d == pytest.approx(
        closes["D"].iloc[-1] / closes["D"].iloc[-6] - bench.iloc[-1] / bench.iloc[-6])


def test_rolling_event_count_excludes_today():
    flags = pd.Series([1, 0, 1, 1, 0], dtype=bool)
    assert rolling_event_count(flags, 3).tolist()[1:] == [1.0, 1.0, 2.0, 2.0]


def test_macro_feature_panel_asof():
    sessions = pd.bdate_range("2025-03-28", "2025-04-08")
    cpi = pd.Series([2.0, 3.0], index=pd.DatetimeIndex(["2025-02-01", "2025-03-01"]))
    panel = macro_feature_panel({"cpi_index": assign_available_from(cpi, "monthly_day3",
                                                                    sessions)}, sessions)
    assert panel.loc["2025-04-02", "cpi_index"] != 3.0
    assert panel.loc["2025-04-03", "cpi_index"] == 3.0


def test_attach_calendar():
    from bist_harness.data.calendar import annotate_calendar

    df = make_ohlcv(10)
    out = attach_calendar(price_features(df), annotate_calendar(df.index))
    assert out["weekday"].iloc[0] == "Mon"


def test_calculate_indicators_columns(ohlcv):
    ind = calculate_indicators(ohlcv)
    for col in ("rsi", "macd", "bb_lower", "atr", "kama_state", "st_state", "cloud_position",
                "support", "volume_regime", "vol_regime"):
        assert col in ind.columns, col
    assert ind["rsi"].dropna().between(0, 100).all()


def test_feature_table_has_groups():
    table = feature_table()
    assert {"market", "sector", "fundamental", "macro", "news", "speech"} <= set(table["group"])


@pytest.mark.parametrize("func", [
    price_features,
    lambda d: calculate_indicators(d, include_sr=False),
], ids=["price_features", "indicators"])
def test_truncation_invariance(func, ohlcv):
    assert_truncation_invariant(func, ohlcv)


def test_sector_features_truncation_invariance():
    closes, idx = _closes()
    groups = {"D": PeerGroup("D", TIER_SECTOR, ("A", "B", "C"), None, False, "high")}

    def run(frame):
        sub = {k: v.loc[: frame.index[-1]] for k, v in closes.items()}
        long = sector_relative_features(sub, groups, windows=(5,))
        cols = ["lag_score", "peer_median_ret", "peer_rank_pct"]
        return long.set_index("date")[cols].reindex(frame.index)

    assert_truncation_invariant(run, pd.DataFrame(index=idx), points=[10, 20, 28])
