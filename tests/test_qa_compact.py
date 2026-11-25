import pytest

from bist_harness.qa.compact import compact, is_pct_key, numbers_in

PCT = ["ret", "gap_vs_group_median", "hit_rate", "closed_rate", "false_positive_rate",
       "mean_rel", "mean_raw_after_cost", "conditional_mean_after_cost", "realization_rate",
       "success_rate", "mean_strength", "ebitda_margin", "ebitda_margin_yoy_change",
       "car_xu100", "mean_car_sector_20d", "pct_change", "usd_try_chg_20d", "roe",
       "share_stock_up_on_usd_up_days", "cost_round_trip", "min_gap", "max_drawdown",
       "group_median_ret", "lag_score"]
RAW = ["net_debt_to_ebitda", "net_debt_to_ebitda_change_vs_prev_report", "daily_correlation",
       "daily_beta_to_usd_try", "p_value_vs_other_weeks", "p_value_bonferroni", "policy_rate",
       "policy_rate_chg_3m", "real_policy_rate", "cpi_yoy", "start_value", "end_value", "max",
       "min", "usd_try", "rsi", "close", "kama_distance", "bb_pct_b", "pe", "pb", "sharpe",
       "change_points", "volume_z", "weekly_correlation"]


@pytest.mark.parametrize("key", PCT)
def test_fractions_become_percent(key):
    assert is_pct_key(key)


@pytest.mark.parametrize("key", RAW)
def test_levels_and_ratios_stay_raw(key):
    assert not is_pct_key(key)


def test_compact_converts_rounds_and_drops():
    out = compact({"ret": -0.050568, "net_debt_to_ebitda": -1.203409, "tail": [1, 2],
                   "nested": [{"hit_rate": 0.35, "n_complete": 20}], "note": "x",
                   "flag": True, "missing": None})
    assert out == {"ret_pct": -5.06, "net_debt_to_ebitda": -1.2034,
                   "nested": [{"hit_rate_pct": 35.0, "n_complete": 20}], "flag": True,
                   "missing": None}
    assert sorted(numbers_in(out)) == [-5.06, -1.2034, 20.0, 35.0]
