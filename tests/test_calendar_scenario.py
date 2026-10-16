import numpy as np
import pandas as pd
import pytest

from bist_harness.data.calendar import annotate_calendar
from bist_harness.research.calendar_patterns import (
    COST,
    consecutive_down_outcomes,
    daily_returns,
    evaluate_calendar,
    forward_compound,
    friday_continuation_outcomes,
    large_down_outcomes,
    mon_tue_wed_down_outcomes,
    oos_stability,
    weekday_outcomes,
)
from bist_harness.research.calendar_patterns import (
    test_weekday_pattern as weekday_test,
)


def panel_with_monday_effect(n_weeks=150, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n_weeks * 5)
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (len(idx), 4)), index=idx, columns=list("ABCD"))
    rets.loc[idx.weekday == 0] -= 0.006  # strong Monday weakness
    return rets, annotate_calendar(idx)


def test_daily_returns_and_forward_compound():
    idx = pd.bdate_range("2025-01-06", periods=4)
    closes = {"A": pd.Series([100, 110, 99, 108.9], index=idx)}
    r = daily_returns(closes)
    assert r["A"].iloc[1] == pytest.approx(0.10)
    fwd = forward_compound(r, 2)
    assert fwd["A"].iloc[0] == pytest.approx(0.99 - 1)
    assert fwd["A"].iloc[-2:].isna().all()


def test_monday_effect_detected():
    rets, cal = panel_with_monday_effect()
    out = weekday_test(rets, cal, "Mon", n_boot=300)
    assert out["mean"] < -0.004 and out["p_cluster_bootstrap"] < 0.01
    fri = weekday_test(rets, cal, "Fri", n_boot=300)
    # Monday weakness lowers the "other days" mean, so Friday shows a small mirror excess
    # of about +0.006/4: weekday tests are not independent of each other.
    assert fri["mean"] == pytest.approx(0.0015, abs=0.001)
    assert abs(fri["mean"]) < abs(out["mean"]) / 3


def test_weekday_outcomes_excludes_half_days():
    rets, cal = panel_with_monday_effect(20)
    cal.loc[cal.index[0], "is_half_day"] = True  # first Monday
    full = weekday_outcomes(rets, cal, "Mon")
    excl = weekday_outcomes(rets, cal, "Mon", exclude_half_days=True)
    assert len(full) - len(excl) == 4


def test_mon_tue_wed_down_pattern():
    idx = pd.bdate_range("2025-01-06", periods=10)  # two full weeks
    rets = pd.DataFrame({"A": [-0.01, -0.01, -0.01, 0.02, 0.01, 0.01, -0.01, -0.01, 0, 0]},
                        index=idx)
    out = mon_tue_wed_down_outcomes(rets, annotate_calendar(idx))
    assert len(out) == 1
    assert out.iloc[0]["value"] == pytest.approx(1.02 * 1.01 - 1)
    assert out.iloc[0]["date"] == idx[2]


def test_short_week_excluded_from_weekday_sequences():
    idx = pd.bdate_range("2025-01-06", periods=5).delete(4)  # Friday holiday
    rets = pd.DataFrame({"A": [-0.01, -0.01, -0.01, 0.02]}, index=idx)
    assert mon_tue_wed_down_outcomes(rets, annotate_calendar(idx)).empty


def test_consecutive_down_resets_at_closure():
    idx = pd.DatetimeIndex(["2025-03-26", "2025-03-27", "2025-03-28", "2025-04-02",
                            "2025-04-03", "2025-04-04", "2025-04-07"])
    rets = pd.DataFrame({"A": [0.01, -0.01, -0.01, -0.01, 0.01, 0.01, 0.0]}, index=idx)
    out = consecutive_down_outcomes(rets, annotate_calendar(idx), 3, 2)
    assert out.empty  # the three down days straddle the bayram closure
    rets2 = pd.DataFrame({"A": [-0.01, -0.01, -0.01, 0.02, 0.01, 0.0, 0.0]}, index=idx)
    out2 = consecutive_down_outcomes(rets2, annotate_calendar(idx), 3, 2)
    assert out2["date"].tolist() == [pd.Timestamp("2025-03-28")]
    assert out2.iloc[0]["value"] == pytest.approx(1.02 * 1.01 - 1)


def test_large_down_trigger():
    idx = pd.bdate_range("2025-01-06", periods=70)
    r = np.full(70, 0.001)
    r[::2] = -0.001
    r[65] = -0.08
    r[66] = 0.03
    rets = pd.DataFrame({"A": r}, index=idx)
    out = large_down_outcomes(rets, 1)
    assert out["date"].tolist() == [idx[65]] and out.iloc[0]["value"] == pytest.approx(0.03)


def test_friday_continuation_values():
    idx = pd.bdate_range("2025-01-06", periods=5)
    rets = pd.DataFrame({"A": [0.01, 0.01, 0.0, 0.0, 0.01], "B": [0.01, 0, 0, 0, -0.02]},
                        index=idx)
    out = friday_continuation_outcomes(rets, annotate_calendar(idx)).set_index("ticker")
    assert out.loc["A", "value"] == 1.0 and out.loc["B", "value"] == -1.0


def test_evaluate_calendar_and_oos():
    rets, cal = panel_with_monday_effect()
    bench = (1 + rets.mean(axis=1)).cumprod()
    train = evaluate_calendar(rets, cal, bench, period=(cal.index[0], cal.index[374]),
                              n_boot=200)
    test = evaluate_calendar(rets, cal, bench, period=(cal.index[375], cal.index[-1]),
                             n_boot=200)
    assert set(train["hypothesis"]) >= {"H2.1", "H2.2", "H2.3", "H2.4", "H2.6", "H2.7"}
    h23 = train.set_index("hypothesis").loc["H2.3"]
    assert h23["mean_after_cost"] == pytest.approx(h23["mean"] - COST)
    stab = oos_stability(train, test).set_index("hypothesis")
    assert bool(stab.loc["H2.1", "same_sign"]) is True


def test_drift_adjustment_removes_unconditional_mean():
    idx = pd.bdate_range("2021-01-04", periods=400)
    rets = pd.DataFrame({"A": np.where(np.arange(400) % 4 == 0, -0.01, 0.006)}, index=idx)
    cal = annotate_calendar(idx)
    raw = evaluate_calendar(rets, cal, n_boot=50).set_index("hypothesis")
    adj = evaluate_calendar(rets, cal, n_boot=50, drift_adjusted=True).set_index("hypothesis")
    assert adj.loc["H2.5_1d", "mean"] != raw.loc["H2.5_1d", "mean"] or raw.loc["H2.5_1d", "n"] == 0
    two_day = forward_compound(rets, 2)["A"].mean()
    if raw.loc["H2.4", "n"]:
        assert adj.loc["H2.4", "mean"] == pytest.approx(raw.loc["H2.4", "mean"] - two_day)
