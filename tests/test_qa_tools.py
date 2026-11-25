"""Question-answering extensions of the 15 tools (ad-hoc peers, periods, conditions)."""

import pytest
from conftest import make_tool_context

from bist_harness.cutoff import cut_context
from bist_harness.tools.service import ToolError, ToolService

CUT = "2026-09-10"


@pytest.fixture(scope="module")
def svc():
    return ToolService(cut_context(make_tool_context(), CUT))


def test_peer_group_rank_matches_manual_returns(svc):
    out = svc.call("rank_sector_relative_strength", as_of=CUT, window=20,
                   peers=["AKBNK", "GARAN", "THYAO"])
    assert out["mode"] == "peer_group" and out["window"] == 20
    rets = {}
    for t in ("AKBNK", "GARAN", "THYAO"):
        c = svc.ds.prices[t]["adj_close"]
        rets[t] = c.iloc[-1] / c.iloc[-21] - 1
    med = sorted(rets.values())[1]
    assert out["group_median_ret"] == pytest.approx(med, abs=1e-6)
    worst = min(rets, key=rets.get)
    assert out["most_lagging"] == worst
    assert out["most_lagging_gap"] == pytest.approx(rets[worst] - med, abs=1e-6)
    m = {r["ticker"]: r for r in out["members"]}
    assert m[worst]["rank_from_bottom"] == 1
    assert m[worst]["loo_median_ret"] == pytest.approx(
        sum(v for k, v in rets.items() if k != worst) / 2, abs=1e-6)
    assert "SMALL_PEER_GROUP" in out["warnings"]
    assert out["window_start"] == svc.ds.prices["AKBNK"].index[-21].date().isoformat()


def test_peer_group_validation(svc):
    with pytest.raises(ToolError, match="at least two"):
        svc.call("rank_sector_relative_strength", as_of=CUT, peers=["AKBNK"])
    with pytest.raises(ToolError, match="unknown"):
        svc.call("rank_sector_relative_strength", as_of=CUT, peers=["AKBNK", "NOPE"])
    with pytest.raises(ToolError, match="ticker or peers"):
        svc.call("rank_sector_relative_strength", as_of=CUT)


def test_ticker_mode_unchanged(svc):
    out = svc.call("rank_sector_relative_strength", ticker="AKBNK", as_of=CUT)
    assert out["lag_score"] == pytest.approx(out["ret"] - out["peer_median_ret"])


def test_catchup_backtest_tool(svc):
    out = svc.call("run_backtest", strategy="catch_up", peers=["AKBNK", "GARAN", "ISCTR"],
                   start="2025-01-01", end=CUT, horizons=[5, 10, 20], min_gap=0.02)
    assert out["strategy"] == "catch_up" and out["execution_lag"] == 1
    assert set(out["horizons"]) == {"5", "10", "20"}
    assert out["end"] <= CUT
    with pytest.raises(ToolError, match="after the analysis date"):
        svc.call("run_backtest", strategy="catch_up", peers=["AKBNK", "GARAN"],
                 start="2025-01-01", end="2026-10-01")
    with pytest.raises(ToolError, match="unknown strategy"):
        svc.call("run_backtest", strategy="momentum", start="2025-01-01", end=CUT)
    with pytest.raises(ToolError, match="variant"):
        svc.call("run_backtest", start="2025-01-01", end=CUT)


def test_weekday_sequence_tool(svc):
    out = svc.call("test_weekday_pattern", ticker="THYAO", start="2024-01-01",
                   end="2025-12-31", condition_days=["Mon", "Tue", "Wed"],
                   condition_sign="down", outcome_days=["Thu", "Fri"], outcome_sign="up",
                   oos_start="2026-01-01", oos_end=CUT)
    assert out["mode"] == "sequence" and "out_of_sample" in out and out["verdict"]
    old = svc.call("test_weekday_pattern", ticker="THYAO", weekday="Mon", start="2025-01-01",
                   end=CUT)
    assert old["pattern"] == "weekday_Mon"
    with pytest.raises(ToolError, match="after the analysis date"):
        svc.call("test_weekday_pattern", ticker="THYAO", start="2024-01-01", end="2025-12-31",
                 condition_days=["Mon"], outcome_days=["Fri"], oos_start="2026-01-01",
                 oos_end="2026-12-31")
    with pytest.raises(ToolError, match="after the condition"):
        svc.call("test_weekday_pattern", ticker="THYAO", start="2024-01-01", end=CUT,
                 condition_days=["Fri"], outcome_days=["Mon"])
