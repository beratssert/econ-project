import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from bist_harness.events.reversal import (
    detect_reversal_events,
    drop_incomplete,
    forward_returns,
    non_overlapping,
    rsi_extrema,
)


@pytest.fixture(scope="module")
def events():
    return detect_reversal_events(make_ohlcv(400), "TEST")


def test_forward_returns_and_right_edge():
    close = pd.Series([100.0, 110, 121, 133.1])
    fwd = forward_returns(close, (1, 2))
    assert fwd["fwd_ret_1d"].iloc[0] == pytest.approx(0.10)
    assert fwd["fwd_ret_2d"].iloc[1] == pytest.approx(0.21)
    assert np.isnan(fwd["fwd_ret_1d"].iloc[-1])
    assert fwd["fwd_ret_2d"].iloc[-2:].isna().all()


def test_rsi_extrema_dated_at_confirmation():
    rsi = pd.Series([50, 45, 40, 33, 30, 28, 31, 40, 50.0])
    ext = rsi_extrema(rsi, order=3)
    # trough value 28 at index 5 is confirmed at index 6 when RSI turns up
    assert ext["rsi_local_trough"].tolist().index(True) == 6
    assert ext.loc[6, "rsi_extreme_value"] == 28


def test_event_records_have_state_and_outcomes(events):
    assert set(events["event_type"]) >= {"bb_lower_touch", "bb_upper_touch",
                                         "rsi_local_trough", "rsi_local_peak"}
    for col in ("rsi_state", "st_state", "kama_state", "cloud_position", "volume_regime",
                "fwd_ret_1d", "fwd_ret_10d", "success_5d", "direction", "bar"):
        assert col in events.columns, col
    assert (events["ticker"] == "TEST").all()


def test_lower_touch_really_touches(events):
    df = make_ohlcv(400)
    from bist_harness.indicators.core import bollinger

    bb = bollinger(df["close"])
    for d in events.loc[events.event_type == "bb_lower_touch", "date"]:
        assert df.loc[d, "low"] <= bb.loc[d, "bb_lower"] + 1e-9


def test_success_direction(events):
    bear = events[(events.direction == "bearish") & events.fwd_ret_5d.notna()]
    assert ((bear.fwd_ret_5d < 0) == bear.success_5d.astype(bool)).all()
    bull = events[(events.direction == "bullish") & events.fwd_ret_5d.notna()]
    assert ((bull.fwd_ret_5d > 0) == bull.success_5d.astype(bool)).all()


def test_right_edge_events_have_nan_outcomes_and_are_dropped():
    df = make_ohlcv(400)
    ev = detect_reversal_events(df, "T")
    last_bar = len(df) - 1
    late = ev[ev.bar > last_bar - 10]
    if late.empty:  # force a late event to exist
        pytest.skip("no event in the last 10 bars for this seed")
    assert late["fwd_ret_10d"].isna().all()
    assert late["success_10d"].isna().all()
    kept = drop_incomplete(ev, 10)
    assert kept["fwd_ret_10d"].notna().all()
    assert kept.attrs["right_edge_dropped"] == len(late)


def test_events_do_not_change_when_future_appended():
    df = make_ohlcv(400)
    cut = 300
    part = detect_reversal_events(df.iloc[:cut], "T")
    full = detect_reversal_events(df, "T")
    key = ["date", "event_type"]
    full_before = full[full.date <= df.index[cut - 1]].set_index(key).sort_index()
    part = part.set_index(key).sort_index()
    assert part.index.equals(full_before.index)
    state_cols = ["rsi", "st_state", "kama_state", "cloud_position", "close"]
    pd.testing.assert_frame_equal(part[state_cols], full_before[state_cols])


def test_non_overlapping_filter():
    ev = pd.DataFrame({"ticker": "T", "event_type": "x", "bar": [0, 2, 5, 6, 11, 12]})
    kept = non_overlapping(ev, 5)
    assert kept["bar"].tolist() == [0, 5, 11]
    assert kept.attrs["raw_count"] == 6 and kept.attrs["kept_count"] == 3
    other = pd.DataFrame({"ticker": ["T", "U"], "event_type": "x", "bar": [0, 1]})
    assert len(non_overlapping(other, 5)) == 2  # different tickers are independent here


def test_all_families_present_on_long_series():
    ev = detect_reversal_events(make_ohlcv(500, seed=3), "T")
    families = {
        "st_flip_bullish", "st_flip_bearish", "kama_cross_up", "kama_cross_down",
        "ichimoku_breakout_up", "ichimoku_breakout_down", "support_touch", "resistance_touch",
        "bb_middle_test_from_above", "rsi_local_trough",
    }
    missing = families - set(ev["event_type"])
    assert not missing, missing


def test_supertrend_flip_event_matches_indicator():
    df = make_ohlcv(400)
    from bist_harness.indicators.registry import calculate_indicators

    ind = calculate_indicators(df, include_sr=False)
    ev = detect_reversal_events(df, "T", indicators=ind, families=("supertrend",))
    flips = ind.index[ind["st_flip"] == 1]
    assert ev.loc[ev.event_type == "st_flip_bullish", "date"].tolist() == list(flips)


def test_reversal_strength_mfe_mae():
    from bist_harness.events.reversal import calculate_reversal_strength

    idx = pd.bdate_range("2025-01-06", periods=5)
    df = pd.DataFrame({"open": 100.0, "high": [101, 106, 104, 103, 103.0],
                       "low": [99, 97, 98, 100, 101.0], "close": [100, 102, 103, 101, 102.0],
                       "volume": 1.0}, index=idx)
    ev = pd.DataFrame({"bar": [0, 0, 3], "direction": ["bullish", "bearish", "bullish"]})
    out = calculate_reversal_strength(df, ev, horizons=(2,))
    assert out.loc[0, "mfe_2d"] == pytest.approx(0.06)
    assert out.loc[0, "mae_2d"] == pytest.approx(-0.03)
    assert out.loc[0, "strength_2d"] == pytest.approx(0.03)
    assert out.loc[1, "mfe_2d"] == pytest.approx(0.03)  # bearish: favourable = drop
    assert out.loc[1, "strength_2d"] == pytest.approx(-0.03)
    assert np.isnan(out.loc[2, "strength_2d"])  # window beyond data
