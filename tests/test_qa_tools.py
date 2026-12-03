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


def test_reversal_period_mode(svc):
    out = svc.call("detect_reversal_events", ticker="THYAO", event_type="bb_lower_touch",
                   as_of=CUT, start="2024-01-01", end=CUT,
                   condition_sets=[["rsi_local_trough", "volume_high"],
                                   ["supertrend_bearish", "below_cloud"]])
    assert out["mode"] == "period" and out["horizons_sessions"] == [1, 3, 5, 10]
    allv = out["all_events"]
    for st in allv["horizons"].values():
        assert st["n_complete"] + st["n_incomplete"] == allv["n_events"]
        assert st["n_success"] + st["n_failure"] == st["n_complete"]
    for cs in out["condition_sets"]:
        assert cs["n_events"] <= allv["n_events"] and cs["definitions"]
    ev = svc._ticker_events("THYAO")
    manual = ev[(ev.event_type == "bb_lower_touch") & (ev.date >= "2024-01-01")]
    assert allv["n_events"] == len(manual)


def test_reversal_period_is_point_in_time(svc):
    early = svc.call("detect_reversal_events", ticker="THYAO", event_type="bb_lower_touch",
                     as_of="2025-06-30", start="2024-01-01")
    assert early["end"] <= "2025-06-30"
    for st in early["all_events"]["horizons"].values():
        assert st["n_complete"] + st["n_incomplete"] == early["all_events"]["n_events"]
    with pytest.raises(ToolError, match="unknown conditions"):
        svc.call("detect_reversal_events", ticker="THYAO", event_type="bb_lower_touch",
                 as_of=CUT, start="2024-01-01", condition_sets=[["moon_phase"]])
    with pytest.raises(ToolError, match="horizons"):
        svc.call("detect_reversal_events", ticker="THYAO", event_type="bb_lower_touch",
                 as_of=CUT, start="2024-01-01", horizons=[7])
    # malformed nesting (seen from the model) is a clean tool error, not a crash
    with pytest.raises(ToolError, match="list of lists"):
        svc.call("detect_reversal_events", ticker="THYAO", event_type="bb_lower_touch",
                 as_of=CUT, start="2024-01-01",
                 condition_sets=[[["volume_high"], ["kama_flattening"]]])


def test_fundamental_period_mode(svc):
    m = svc.call("get_fundamental_metrics", ticker="TUPRS", start="2024-01-01", end=CUT)
    assert m["mode"] == "period" and m["n_reports"] == 3
    assert [r["fiscal_period"] for r in m["reports"]] == ["2024Q4", "2025Q1", "2025Q2"]
    assert all(r["available_from"] > r["kap_disclosure_ts"][:10] or
               r["available_from"] == r["kap_disclosure_ts"][:10] for r in m["reports"])
    assert "PERIODS_MISSING_FROM_DATASET" in m["warnings"]
    assert "reaction" not in m["reports"][0]
    c = svc.call("calculate_fundamental_change", ticker="TUPRS", start="2024-01-01", end=CUT)
    r0 = c["reports"][0]["reaction"]
    assert set(r0) == {"1", "5", "20"} and r0["20"]["complete"]
    assert c["improving_vs_not"]["improving"]["n"] + c["improving_vs_not"]["not_improving"][
        "n"] <= c["n_reports"]
    assert "causality_note" in c
    assert "pre_disclosure" not in c["reports"][0]  # only on request
    c = svc.call("calculate_fundamental_change", ticker="TUPRS", start="2024-01-01", end=CUT,
                 include_momentum=True)
    pre = c["reports"][0]["pre_disclosure"]
    assert pre["day_minus_1"] < c["reports"][0]["available_from"]
    split = pre["split"]["20"]
    assert split["car_minus_drift"] == pytest.approx(
        split["car_xu100"] - split["pre_drift_car"], abs=1e-5)
    assert "momentum_split_method" in c
    assert "pre_disclosure" not in m["reports"][0]
    none = svc.call("get_fundamental_metrics", ticker="GARAN", start="2024-01-01", end=CUT)
    assert none["available"] is False


def test_fundamental_reaction_window_incomplete_at_cutoff():
    from bist_harness.tools.service import ToolService

    ctx = cut_context(make_tool_context(), "2025-08-20")  # 2025Q2 disclosed 2025-08-09
    svc = ToolService(ctx)
    c = svc.call("calculate_fundamental_change", ticker="TUPRS", start="2025-01-01",
                 end="2025-08-20")
    last = c["reports"][-1]
    assert last["fiscal_period"] == "2025Q2"
    assert last["reaction"]["1"]["complete"] and not last["reaction"]["20"]["complete"]
    assert last["reaction"]["20"]["ret"] is None
    assert "2025Q2:20d" in c["incomplete_windows"]
    assert "INCOMPLETE_REACTION_WINDOWS" in c["warnings"]


def test_gate_reads_period_fundamentals(svc):
    aid = "gate1"
    svc.call("calculate_fundamental_change", aid, ticker="TUPRS", start="2024-01-01", end=CUT)
    gate = svc.call("check_data_quality", ticker="TUPRS", as_of=CUT, analysis_id=aid)
    assert gate["status"] != "HARD_BLOCK"


def test_macro_period_mode_with_fx_relationship(svc):
    out = svc.call("get_macro_context", start="2024-01-01", end=CUT, ticker="THYAO")
    assert out["mode"] == "period" and out["end_session"] <= CUT
    usd = out["series"]["usd_try"]
    assert usd["pct_change"] == pytest.approx(usd["end_value"] / usd["start_value"] - 1,
                                              abs=1e-5)
    assert "policy_rate_decisions" in out
    fx = out["fx_relationship"]
    assert fx["ticker"] == "THYAO" and fx["n_days"] > 100 and "note" in fx
    assert out["snapshot_at_end"]["as_of"] <= CUT
    snap = svc.call("get_macro_context", as_of=CUT)
    assert "values" in snap


def test_mcp_publishes_question_answering_parameters(svc):
    import asyncio

    from mcp import Client

    from bist_harness.mcp_server.server import build_server

    async def run():
        async with Client(build_server(svc)) as client:
            tools = await client.list_tools()
            res = await client.call_tool("rank_sector_relative_strength", {
                "as_of": CUT, "peers": ["AKBNK", "GARAN", "ISCTR"]})
            return {t.name: t.input_schema for t in tools.tools}, res

    schemas, res = asyncio.run(run())
    expect = {
        "rank_sector_relative_strength": {"peers", "window", "as_of"},
        "run_backtest": {"strategy", "peers", "horizons", "min_gap", "entry_rules",
                         "exit_rules", "hold_days", "periods"},
        "get_stock_history": {"stats", "benchmark", "peers"},
        "test_weekday_pattern": {"condition_days", "outcome_days", "oos_start", "oos_end"},
        "detect_reversal_events": {"start", "end", "horizons", "condition_sets", "rules",
                                   "segments", "direction", "pivot", "squeeze_pct"},
        "get_fundamental_metrics": {"start", "end"},
        "calculate_fundamental_change": {"start", "end", "include_price_reaction",
                                         "include_momentum"},
        "get_macro_context": {"start", "end", "ticker"},
    }
    for tool, params in expect.items():
        assert params <= set(schemas[tool]["properties"]), tool
    assert len(schemas) == 15
    assert res.structured_content["mode"] == "peer_group" and not res.is_error


def test_gate_reads_period_reversal_counts(svc):
    aid = "gate2"
    svc.call("detect_reversal_events", aid, ticker="THYAO", event_type="bb_lower_touch",
             as_of=CUT, start="2024-01-01")
    gate = svc.call("check_data_quality", ticker="THYAO", as_of=CUT, analysis_id=aid)
    assert gate["status"] in ("PASS", "PASS_WITH_WARNINGS", "INVESTIGATE")


def test_period_stats_mode_and_ranking(svc):
    out = svc.call("get_stock_history", ticker="AKBNK", start="2024-01-01", end=CUT,
                   benchmark="XU100", peers=["GARAN", "ISCTR"])
    assert out["mode"] == "period_stats" and out["max_drawdown"] <= 0
    assert "excess_return" in out["benchmark"]
    ranks = out["ranking"]
    assert [r["rank"] for r in ranks] == [1, 2, 3]
    assert ranks[0]["total_return"] >= ranks[-1]["total_return"]
    peers = sorted(r["total_return"] for r in ranks if r["ticker"] != "AKBNK")
    assert out["excess_vs_peer_median"] == pytest.approx(
        out["total_return"] - sum(peers) / 2, abs=1e-5)
    plain = svc.call("get_stock_history", ticker="AKBNK", start="2024-01-01", end=CUT)
    assert "mode" not in plain  # the default output is unchanged


def test_condition_scan_mode_is_point_in_time(svc):
    out = svc.call("detect_reversal_events", ticker="THYAO", event_type="condition_scan",
                   as_of="2025-06-30", start="2024-01-01", rules=["rsi_below_40"],
                   horizons=[20], segments=[{"name": "a", "start": "2024-01-01",
                                             "end": "2024-12-31"}])
    assert out["mode"] == "condition_scan" and out["as_of"] <= "2025-06-30"
    assert all(e["date"] <= "2025-06-30" for e in out["event_list"])
    assert out["segments"][0]["name"] == "a"
    with pytest.raises(ToolError, match="after the analysis date"):
        svc.call("detect_reversal_events", ticker="THYAO", event_type="condition_scan",
                 as_of=CUT, start="2024-01-01", rules=["rsi_below_40"],
                 segments=[{"start": "2026-01-01", "end": "2026-12-31"}])
    with pytest.raises(ToolError, match="unknown rule"):
        svc.call("detect_reversal_events", ticker="THYAO", event_type="condition_scan",
                 as_of=CUT, start="2024-01-01", rules=["rsi_under_30"])


def test_squeeze_and_divergence_modes(svc):
    sq = svc.call("detect_reversal_events", ticker="THYAO", event_type="bb_squeeze",
                  as_of=CUT, start="2025-01-01")
    assert sq["mode"] == "bb_squeeze" and "bandwidth_threshold" in sq
    dv = svc.call("detect_reversal_events", ticker="THYAO",
                  event_type="rsi_bearish_divergence", as_of=CUT, start="2024-01-01")
    assert dv["kind"] == "bearish" and isinstance(dv["pivots"], list)


def test_rule_backtest_mode(svc):
    out = svc.call("run_backtest", strategy="rule", ticker="THYAO", start="2024-01-01",
                   end=CUT, entry_rules=["rsi_below_40"], hold_days=5,
                   periods=[{"name": "IS", "start": "2024-01-01", "end": "2025-06-30"},
                            {"name": "OOS", "start": "2025-07-01", "end": CUT}])
    assert [p["name"] for p in out["periods"]] == ["IS", "OOS"]
    assert out["cost_per_side"] > 0
    for p in out["periods"]:
        assert "buy_and_hold_return" in p and p["n_trades"] >= 0
    with pytest.raises(ToolError, match="needs `ticker`"):
        svc.call("run_backtest", strategy="rule", start="2024-01-01", end=CUT,
                 entry_rules=["rsi_below_40"], hold_days=5)


def test_gate_reads_scan_outputs(svc):
    aid = "gate-scan"
    svc.call("detect_reversal_events", aid, ticker="THYAO", event_type="condition_scan",
             as_of=CUT, start="2024-01-01", rules=["rsi_below_40"])
    svc.call("detect_reversal_events", aid, ticker="THYAO", event_type="bb_squeeze",
             as_of=CUT, start="2025-01-01")
    svc.call("detect_reversal_events", aid, ticker="THYAO",
             event_type="rsi_bearish_divergence", as_of=CUT, start="2024-01-01")
    svc.call("run_backtest", aid, strategy="rule", ticker="THYAO", start="2024-01-01",
             end=CUT, entry_rules=["rsi_below_40"], hold_days=5)
    gate = svc.call("check_data_quality", ticker="THYAO", as_of=CUT, analysis_id=aid)
    assert gate["status"] in {"PASS", "PASS_WITH_WARNINGS", "INVESTIGATE", "ANALYSIS_UNSAFE"}
