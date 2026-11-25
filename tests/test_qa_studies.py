import numpy as np
import pandas as pd
import pytest

from bist_harness.research.qa_studies import ROUND_TRIP, catchup_backtest


def _closes():
    """Three members; C drops 10% over days 20-24 and recovers fully by day 30."""
    idx = pd.bdate_range("2024-01-01", periods=80)
    a = pd.Series(100.0, index=idx)
    b = pd.Series(100.0, index=idx)
    c = pd.Series(100.0, index=idx)
    c.iloc[20:25] = np.linspace(98, 90, 5)
    c.iloc[25:30] = np.linspace(92, 100, 5)
    c.iloc[30:] = 100.0
    return pd.DataFrame({"A": a, "B": b, "C": c})


def test_catchup_detects_closed_gap():
    out = catchup_backtest(_closes(), "2024-01-01", "2024-04-30", window=5, horizons=(5, 10),
                           min_gap=0.05, cooldown=20)
    assert out["n_signals"] == 1
    sig = out["recent_signals"][0]
    assert sig["ticker"] == "C" and sig["gap"] <= -0.05
    h5 = out["horizons"]["5"]
    assert h5["n_complete"] == 1 and h5["n_closed"] == 1 and h5["n_false_positive"] == 0
    assert h5["hit_rate"] == 1.0
    assert h5["mean_raw_after_cost"] == pytest.approx(sig["raw_5d"] - ROUND_TRIP)


def test_signals_near_end_are_incomplete_not_filled():
    closes = _closes()
    out = catchup_backtest(closes, "2024-01-01", closes.index[24], window=5, horizons=(5,),
                           min_gap=0.05)
    h5 = out["horizons"]["5"]
    assert h5["n_complete"] == 0 and h5["n_incomplete"] == 1
    assert out["incomplete_signal_dates"]
    assert "NO_COMPLETE_SIGNALS_5D" in out["warnings"]


def test_end_limits_outcomes_even_if_later_prices_exist():
    closes = _closes()
    full = catchup_backtest(closes, "2024-01-01", closes.index[40], window=5, horizons=(5,),
                            min_gap=0.05)
    later = closes.copy()
    later.iloc[41:] *= 5
    assert catchup_backtest(later, "2024-01-01", closes.index[40], window=5, horizons=(5,),
                            min_gap=0.05) == full


def test_strong_sector_filter_and_ticker_filter():
    out = catchup_backtest(_closes(), "2024-01-01", "2024-04-30", window=5, horizons=(5,),
                           min_gap=0.05, require_strong_sector=True)
    assert out["n_signals"] == 0  # the group median return is 0, not strong
    out = catchup_backtest(_closes(), "2024-01-01", "2024-04-30", window=5, horizons=(5,),
                           min_gap=0.05, ticker="A")
    assert out["n_signals"] == 0


def _weekly_returns(n_weeks=60, seed=1, plant=True):
    from bist_harness.data.calendar import annotate_calendar
    from bist_harness.research.qa_studies import WEEKDAYS

    idx = pd.bdate_range("2024-01-01", periods=n_weeks * 5, name="date")
    rng = np.random.default_rng(seed)
    r = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    if plant:  # every 3rd week: Mon-Wed down, Thu-Fri strongly up
        for w in range(0, n_weeks, 3):
            d = idx[w * 5: w * 5 + 5]
            r[d[:3]] = -0.01
            r[d[3:]] = 0.02
    assert list(idx[:5].strftime("%a")) == list(WEEKDAYS)
    return r, annotate_calendar(idx)


def test_weekday_sequence_counts_and_verdict():
    from bist_harness.research.qa_studies import weekday_sequence_study

    r, cal = _weekly_returns()
    out = weekday_sequence_study(r, cal, ["Mon", "Tue", "Wed"], "down", ["Thu", "Fri"], "up",
                                 ("2024-01-01", "2024-08-31"), ("2024-09-01", "2025-12-31"))
    ins = out["in_sample"]
    assert ins["n_full_weeks"] > 0 and ins["n_condition_weeks"] >= ins["n_pattern_realized"]
    assert ins["conditional"]["mean"] > ins["unconditional"]["mean"]
    assert ins["p_value_bonferroni"] == pytest.approx(min(1, ins["p_value_vs_other_weeks"] * 32))
    assert out["out_of_sample"]["start"] == "2024-09-01"
    assert out["verdict"] in ("PERSISTS_OUT_OF_SAMPLE", "IN_SAMPLE_SIGNIFICANT",
                              "DID_NOT_PERSIST_OUT_OF_SAMPLE")
    manual = 0
    for w in range(len(r) // 5):
        d = r.iloc[w * 5: w * 5 + 5]
        if d.index[0] >= pd.Timestamp("2024-01-01") and d.index[-1] <= pd.Timestamp("2024-08-31"):
            manual += bool((d.iloc[:3] < 0).all())
    assert ins["n_condition_weeks"] == manual


def test_weekday_sequence_rejects_bad_specs():
    from bist_harness.research.qa_studies import weekday_sequence_study

    r, cal = _weekly_returns(10)
    for cond, outc in ((["Thu"], ["Mon"]), (["Mon"], ["Mon"]), (["Sat"], ["Fri"]), ([], ["Fri"])):
        with pytest.raises(ValueError):
            weekday_sequence_study(r, cal, cond, "down", outc, "up", ("2024-01-01", "2024-12-31"))


def test_no_pattern_is_not_significant():
    from bist_harness.research.qa_studies import weekday_sequence_study

    r, cal = _weekly_returns(120, seed=5, plant=False)
    out = weekday_sequence_study(r, cal, ["Mon", "Tue", "Wed"], "down", ["Thu", "Fri"], "up",
                                 ("2024-01-01", "2026-12-31"))
    assert out["verdict"] in ("NOT_SIGNIFICANT_IN_SAMPLE", "INSUFFICIENT_DATA")


def test_expected_missing_quarters():
    from bist_harness.research.qa_studies import expected_missing_quarters

    have = ["2024Q4", "2025Q1", "2025Q2"]
    missing = expected_missing_quarters(have, "2024-01-01", "2025-09-30")
    assert missing[:4] == ["2023Q4", "2024Q1", "2024Q2", "2024Q3"]
    assert "2024Q4" not in missing and "2025Q2" not in missing


def test_fx_relationship_on_known_series():
    from bist_harness.research.qa_studies import fx_stock_relationship

    idx = pd.bdate_range("2024-01-01", periods=120)
    rng = np.random.default_rng(3)
    usd_r = rng.normal(0.001, 0.005, len(idx))
    usd = pd.Series(30 * np.cumprod(1 + usd_r), index=idx)
    stock = pd.Series(100 * np.cumprod(1 + 2 * usd_r), index=idx)  # beta 2, perfect corr
    bench = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx))), index=idx)
    out = fx_stock_relationship(stock, usd, bench, idx[0], idx[-1])
    assert out["daily_correlation"] == pytest.approx(1.0, abs=1e-6)
    assert out["daily_beta_to_usd_try"] == pytest.approx(2.0, abs=1e-6)
    assert out["share_stock_up_on_usd_up_days"] == 1.0 and out["n_usd_up_days_stock_fell"] == 0
    with pytest.raises(ValueError, match="30"):
        fx_stock_relationship(stock, usd, bench, idx[0], idx[10])
