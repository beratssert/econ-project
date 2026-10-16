import numpy as np
import pandas as pd
import pytest

from bist_harness.research.fundamental_reaction import (
    add_change_buckets,
    clustered_ols,
    composite_fundamental_score,
    disclosure_event_returns,
    fundamental_vs_technical,
    group_reaction_table,
    valuation_change,
)
from bist_harness.universe import TIER_SECTOR, PeerGroup

IDX = pd.bdate_range("2025-01-02", periods=200)


def closes():
    base = pd.Series(np.linspace(100, 120, 200), index=IDX)
    stock = base.copy()
    stock.iloc[50:] *= 1.05  # +5% jump on day 0 (index 50)
    return {"S": stock, "P1": base, "P2": base * 1.0, "P3": base}, base


def test_car_definitions():
    c, bench = closes()
    groups = {"S": PeerGroup("S", TIER_SECTOR, ("P1", "P2", "P3"), None, False, "high")}
    events = pd.DataFrame({"ticker": ["S"], "fiscal_period": ["2025Q1"],
                           "available_from": [IDX[50]], "is_bank": [False]})
    out = disclosure_event_returns(events, c, bench, groups).iloc[0]
    raw = c["S"].iloc[51] / c["S"].iloc[49] - 1
    m = bench.iloc[51] / bench.iloc[49] - 1
    assert out["ret_1d"] == pytest.approx(raw)
    assert out["car_xu100_1d"] == pytest.approx(raw - m)
    assert out["car_sector_1d"] == pytest.approx(raw - m)  # peers equal the benchmark
    m20 = bench.iloc[70] / bench.iloc[49] - 1
    assert out["car_xu100_20d"] == pytest.approx(0.05 * (1 + m20))  # jump compounds with drift
    assert abs(out["pre_drift_xu100"]) < 1e-9
    assert out["disclosure_week"].startswith("2025-W")


def test_right_edge_car_is_nan():
    c, bench = closes()
    groups = {"S": PeerGroup("S", TIER_SECTOR, ("P1",), None, False, "high")}
    events = pd.DataFrame({"ticker": ["S"], "fiscal_period": ["2025Q2"],
                           "available_from": [IDX[-5]], "is_bank": [False]})
    out = disclosure_event_returns(events, c, bench, groups).iloc[0]
    assert pd.notna(out["car_xu100_1d"]) and np.isnan(out["car_xu100_20d"])


def test_change_buckets_and_composite():
    react = pd.DataFrame({"ticker": list("ABCDEF"), "fiscal_period": "2025Q1",
                          "is_bank": [False] * 6})
    changes = pd.DataFrame({"ticker": list("ABCDEF"), "fiscal_period": "2025Q1",
                            "revenue_growth_ytd": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                            "net_debt_to_ebitda_chg": [1, 0, -1, 0, 1, -1.0]})
    out = add_change_buckets(react, changes, ("revenue_growth_ytd",))
    assert out["revenue_growth_ytd_tercile"].tolist() == ["low", "low", "mid", "mid", "high",
                                                          "high"]
    score = composite_fundamental_score(out.merge(changes), ("revenue_growth_ytd",),
                                        ("net_debt_to_ebitda_chg",))
    assert score.iloc[5] > score.iloc[0]


def test_clustered_ols_recovers_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    clusters = np.repeat(np.arange(30), 10)
    y = 0.5 * x + rng.normal(0, 0.1, 300) + np.repeat(rng.normal(0, 0.2, 30), 10)
    res = clustered_ols(y, x, clusters)
    assert res["beta"] == pytest.approx(0.5, abs=0.05)
    assert res["clusters"] == 30 and res["t"] > 5
    assert np.isnan(clustered_ols([1, 2], [1, 2], [0, 0])["beta"])


def test_group_table_and_two_by_two():
    df = pd.DataFrame({
        "g": ["a"] * 6 + ["b"] * 6,
        "car_xu100_20d": [0.01, 0.02, 0.03, 0.0, 0.01, 0.02] + [-0.01] * 6,
        "disclosure_week": ["W1", "W1", "W2", "W2", "W3", "W3"] * 2,
        "score": [1, 1, 1, -1, -1, -1] * 2,
        "weak": [True, False] * 6,
    })
    table = group_reaction_table(df, "g", ("car_xu100_20d",), n_boot=100)
    a = table[table.g == "a"].iloc[0]
    assert a["n"] == 6 and a["weeks"] == 3 and a["ci_low"] <= a["mean"] <= a["ci_high"]
    two = fundamental_vs_technical(df, "score", "weak")
    assert set(zip(two.fundamental, two.technical, strict=True)) == {
        ("positive", "weak"), ("positive", "strong"), ("negative", "weak"),
        ("negative", "strong")}


def test_valuation_change_moves_with_price():
    react = pd.DataFrame({"ticker": ["S"], "fiscal_period": ["2025Q1"], "ret_20d": [0.10]})
    metrics = pd.DataFrame({"ticker": ["S"], "fiscal_period": ["2025Q1"], "pe": [10.0],
                            "pb": [2.0]})
    out = valuation_change(react, metrics).iloc[0]
    assert out["pe_after"] == pytest.approx(11.0) and out["pb_after"] == pytest.approx(2.2)
