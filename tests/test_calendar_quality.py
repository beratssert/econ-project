from datetime import date

import numpy as np
import pandas as pd
import pytest

from bist_harness.data.calendar import annotate_calendar, half_days, xist_calendar
from bist_harness.data.quality import (
    HARD,
    check_price_history,
    clean_price_history,
    flag_limit_days,
)


@pytest.fixture(scope="module")
def cal_2025():
    return xist_calendar(date(2025, 1, 1), date(2025, 12, 31))


def test_bayram_closures_and_half_days(cal_2025):
    idx = cal_2025.index
    # Ramazan Bayrami 2025: closed 31 Mar - 1 Apr; Kurban Bayrami: closed 6-9 Jun.
    for closed in ("2025-03-31", "2025-04-01", "2025-06-06", "2025-06-09"):
        assert pd.Timestamp(closed) not in idx
    assert cal_2025.loc["2025-06-05", "is_half_day"]
    assert cal_2025.loc["2025-10-28", "is_half_day"]
    assert not cal_2025.loc["2025-06-04", "is_half_day"]


def test_post_holiday_and_short_week(cal_2025):
    assert cal_2025.loc["2025-04-02", "post_holiday"]
    assert cal_2025.loc["2025-04-02", "is_short_week"]
    assert not cal_2025.loc["2025-04-08", "post_holiday"]  # normal Tuesday
    assert not cal_2025.loc["2025-04-07", "post_holiday"]  # Monday after a weekend


def test_annotate_calendar_toy():
    idx = pd.DatetimeIndex(["2025-01-06", "2025-01-07", "2025-01-13", "2025-01-14"])
    df = annotate_calendar(idx, pd.DatetimeIndex(["2025-01-07"]))
    assert list(df["weekday"]) == ["Mon", "Tue", "Mon", "Tue"]
    assert list(df["post_holiday"]) == [False, False, True, False]
    assert df["is_short_week"].all()
    assert df.loc["2025-01-07", "is_half_day"]


def test_half_days_within_range():
    hd = half_days(date(2026, 1, 1), date(2026, 10, 16))
    assert pd.Timestamp("2026-10-28") not in hd
    assert pd.Timestamp("2026-05-26") in hd


def make_prices(n=300, start="2023-01-02"):
    idx = pd.bdate_range(start, periods=n)
    close = 100 * np.cumprod(1 + np.full(n, 0.001))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "adj_close": close, "volume": 1e6}, index=idx)
    df.index.name = "date"
    return df


def test_clean_history_ok():
    df = make_prices()
    report = check_price_history(df, "X", df.index, expected_start=date(2023, 1, 2),
                                 freeze=df.index[-1].date())
    assert report.status == "OK", report.issues
    assert report.coverage == 1.0


def test_empty_history_blocks():
    report = check_price_history(make_prices().iloc[:0], "X")
    assert report.status == "BLOCK" and "BROKEN_HISTORY" in report.codes()


def test_nonpositive_price_blocks():
    df = make_prices()
    df.iloc[10, df.columns.get_loc("close")] = 0
    assert "NONPOSITIVE_OR_NAN_PRICE" in check_price_history(df, "X").codes()


def test_wrong_ticker_blocks():
    df = make_prices()
    df.attrs["metadata"] = {"symbol": "ASELS.IS"}
    report = check_price_history(df, "THYAO", expected_symbol="THYAO.IS")
    assert report.status == "BLOCK" and "WRONG_TICKER" in report.codes()


def test_missing_sessions_severity():
    df = make_prices()
    sessions = df.index
    few = check_price_history(df.drop(df.index[5:7]), "X", sessions,
                              expected_start=date(2023, 1, 2), freeze=df.index[-1].date())
    assert {i.code: i.severity for i in few.issues}["MISSING_SESSIONS"] != HARD
    many = check_price_history(df.drop(df.index[5:60]), "X", sessions,
                               expected_start=date(2023, 1, 2), freeze=df.index[-1].date())
    assert many.status == "BLOCK"


def test_price_jump_and_short_history_and_late_start():
    df = make_prices(n=100, start="2025-06-02")
    df.iloc[50:, df.columns.get_loc("adj_close")] *= 1.5
    codes = check_price_history(df, "TRALT", expected_start=date(2020, 1, 2)).codes()
    assert {"PRICE_JUMP", "SHORT_HISTORY", "LATE_START"} <= codes


def test_stale_data_against_calendar():
    df = make_prices()
    sessions = pd.bdate_range(df.index[0], periods=len(df) + 20)
    report = check_price_history(df, "X", sessions, expected_start=date(2023, 1, 2),
                                 freeze=sessions[-1].date())
    assert "STALE_DATA" in report.codes()


def test_stale_prices_zero_volume_run():
    df = make_prices()
    df.iloc[100:110, df.columns.get_loc("close")] = df["close"].iloc[100]
    df.iloc[100:110, df.columns.get_loc("volume")] = 0
    assert "STALE_PRICES" in check_price_history(df, "X").codes()


def test_flag_limit_days_uses_prev_close():
    idx = pd.bdate_range("2025-01-06", periods=4)
    df = pd.DataFrame({"open": [100, 110, 105, 94.0], "close": [100, 110, 105, 94.0]}, index=idx)
    flags = flag_limit_days(df)
    assert flags.loc[idx[1], "limit_up_close"] and flags.loc[idx[1], "limit_up_open"]
    assert flags.loc[idx[3], "limit_down_close"]
    assert not flags.loc[idx[2]].any()


def test_clean_drops_non_sessions_and_repairs_unadjusted_split():
    df = make_prices(n=40, start="2024-08-01")
    split_day = df.index[30]
    for col in ("open", "high", "low", "close", "adj_close"):
        df.loc[split_day:, col] = df.loc[split_day:, col] / 3  # 1:3 bonus issue, unadjusted
    sessions = df.index.delete(10)  # one row on a closed day
    cleaned = clean_price_history(df, sessions)
    assert df.index[10] not in cleaned.index
    info = cleaned.attrs["cleaning"]
    assert info["dropped_non_sessions"] == [df.index[10].date().isoformat()]
    assert [r["date"] for r in info["corporate_action_repairs"]] == [split_day.date().isoformat()]
    rets = cleaned["adj_close"].pct_change().dropna()
    assert rets.abs().max() < 0.05
    report = check_price_history(cleaned, "X")
    assert "REPAIRED_CORPORATE_ACTION" in report.codes()
    assert "PRICE_JUMP" not in report.codes()


def test_jump_after_market_closure_is_not_repaired():
    idx = pd.DatetimeIndex(["2023-02-06", "2023-02-07", "2023-02-15", "2023-02-16"])
    close = pd.Series([100, 95, 120, 121.0], index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                       "adj_close": close, "volume": 1.0})
    cleaned = clean_price_history(df, idx)
    assert cleaned.attrs["cleaning"]["corporate_action_repairs"] == []
    report = check_price_history(cleaned, "X")
    assert "POST_CLOSURE_MOVE" in report.codes() and "PRICE_JUMP" not in report.codes()


def test_limit_flags_use_adjusted_prices():
    idx = pd.bdate_range("2025-01-06", periods=3)
    df = pd.DataFrame({"open": [100, 34, 34.0], "close": [100, 33.5, 34.0],
                       "adj_close": [33.0, 33.5, 34.0]}, index=idx)
    assert not flag_limit_days(df).loc[idx[1]].any()
