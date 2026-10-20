import asyncio

import pytest
from conftest import make_tool_context
from mcp import Client

from bist_harness.mcp_server.server import build_server
from bist_harness.tools.service import ToolError, ToolService

AS_OF = "2026-10-16"


@pytest.fixture(scope="module")
def service():
    return ToolService(make_tool_context())


def test_all_15_tools_exist(service):
    assert len(ToolService.TOOL_NAMES) == 15
    for name in ToolService.TOOL_NAMES:
        assert callable(getattr(service, name))


def test_market_and_indicator_tools(service):
    hist = service.call("get_stock_history", ticker="AKBNK", start="2026-01-01", end=AS_OF)
    assert hist["rows"] > 100 and hist["version"] == "v0" and len(hist["tail"]) == 5
    ind = service.call("calculate_indicators", ticker="AKBNK", as_of=AS_OF)
    assert ind["as_of"] == AS_OF and 0 <= ind["rsi"] <= 100
    assert ind["st_state"] in ("bullish", "bearish")
    idx = service.call("get_index_history", index="XU100", start="2026-01-01", end=AS_OF)
    assert idx["rows"] > 100


def test_unknown_inputs_raise(service):
    with pytest.raises(ToolError):
        service.call("place_order", ticker="AKBNK")
    with pytest.raises(ToolError):
        service.call("calculate_indicators", ticker="NOPE", as_of=AS_OF)
    with pytest.raises(ToolError):
        service.call("detect_reversal_events", ticker="AKBNK", event_type="moon", as_of=AS_OF)


def test_reversal_stats_are_point_in_time(service):
    early = service.call("detect_reversal_events", ticker="AKBNK", event_type="bb_lower_touch",
                         as_of="2025-06-02", horizon=5)
    late = service.call("detect_reversal_events", ticker="AKBNK", event_type="bb_lower_touch",
                        as_of=AS_OF, horizon=5)
    assert early["n_events"] <= late["n_events"]
    assert early["last_event_date"] is None or early["last_event_date"] <= "2025-06-02"


def test_sector_rank_uses_leave_one_out(service):
    out = service.call("rank_sector_relative_strength", ticker="AKBNK", as_of=AS_OF)
    assert out["peer_tier"] == "sector" and "AKBNK" not in out["peers"]
    assert out["lag_score"] == pytest.approx(out["ret"] - out["peer_median_ret"])


def test_fundamental_tools_point_in_time(service):
    before = service.call("get_fundamental_metrics", ticker="TUPRS", as_of="2025-03-03")
    assert before["available"] is False
    after = service.call("get_fundamental_metrics", ticker="TUPRS", as_of="2025-05-08")
    assert after["fiscal_period"] == "2025Q1"
    ch = service.call("calculate_fundamental_change", ticker="TUPRS", as_of="2025-08-11")
    assert ch["fiscal_period"] == "2025Q2" and ch["revenue_qoq"] is not None


def test_macro_news_speech_tools(service):
    ctx = service.call("get_macro_context", as_of="2025-04-18")
    assert ctx["values"]["policy_rate"] == 46.0
    news = service.call("get_news_events", as_of="2025-05-09", ticker="ASELS")
    assert news["events"] == [] or news["events"][0]["headline"]
    speech = service.call("get_speech_features", as_of=AS_OF)
    assert speech["claims"] == []


def test_weekday_and_sr_tools(service):
    wd = service.call("test_weekday_pattern", ticker="AKBNK", weekday="Mon",
                      start="2025-01-01", end=AS_OF)
    assert wd["n"] > 20
    sr = service.call("find_support_resistance", ticker="AKBNK", as_of=AS_OF)
    assert "zones" in sr


def test_backtest_tool_reports_timing(service):
    bt = service.call("run_backtest", variant="B", start="2025-01-02", end=AS_OF)
    assert bt["execution_lag"] == 1 and bt["status"] == "descriptive_backtest"
    assert "excess_vs_xu100" in bt
    e = service.call("run_backtest", variant="E", start="2025-01-02", end=AS_OF)
    assert e["status"] == "forward_preview_only"


def test_call_log_gate_and_bundle(service):
    aid = service.new_analysis_id()
    for tool, args in (
        ("rank_sector_relative_strength", {"ticker": "AKBNK", "as_of": AS_OF}),
        ("calculate_indicators", {"ticker": "AKBNK", "as_of": AS_OF}),
        ("detect_reversal_events", {"ticker": "AKBNK", "event_type": "bb_lower_touch",
                                    "as_of": AS_OF}),
        ("get_macro_context", {"as_of": AS_OF}),
    ):
        service.call(tool, aid, **args)
    assert [c.call_id for c in service.calls[aid]] == ["c1", "c2", "c3", "c4"]
    gate = service.call("check_data_quality", ticker="AKBNK", as_of=AS_OF, analysis_id=aid)
    assert gate["status"] in ("PASS", "PASS_WITH_WARNINGS", "INVESTIGATE")
    bundle = service.call("build_evidence_bundle", analysis_id=aid, ticker="AKBNK", as_of=AS_OF,
                          gate_status=gate["status"])
    assert bundle["committed"] and bundle["proposed_state"]
    assert {e["source_call_id"] for e in bundle["committed"]} <= {"c1", "c2", "c3", "c4"}


def test_mcp_server_lists_and_calls_tools(service):
    server = build_server(service)

    async def run():
        async with Client(server) as client:
            tools = await client.list_tools()
            result = await client.call_tool("calculate_indicators",
                                            {"ticker": "AKBNK", "as_of": AS_OF})
            return tools, result

    tools, result = asyncio.run(run())
    names = {t.name for t in tools.tools}
    reversal = next(t for t in tools.tools if t.name == "detect_reversal_events")
    assert "bb_lower_touch" in str(reversal.input_schema["properties"]["event_type"])
    assert names == set(ToolService.TOOL_NAMES)
    assert result.structured_content["ticker"] == "AKBNK"
    assert not result.is_error
