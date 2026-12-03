"""MCP server exposing the 15 deterministic tools of assignment section 22.

The server only wraps ToolService; it holds no reasoning. Every tool accepts an optional
`analysis_id` so calls are recorded for evidence building and replay. Run with stdio:

    python -m bist_harness.mcp_server.server
"""

from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from bist_harness.events.reversal import EVENT_DIRECTION
from bist_harness.tools.service import SCAN_EVENT_TYPES, ToolService

# published as an enum in the tool schema: technical events plus the scan modes
EventType = Literal[tuple(EVENT_DIRECTION) + SCAN_EVENT_TYPES]

INSTRUCTIONS = (
    "Deterministic BIST 100 research tools for an educational harness. Tools calculate; they "
    "never place orders or give investment advice. All tools are point-in-time at `as_of`."
)


def build_server(service: ToolService) -> MCPServer:
    server = MCPServer("bist-harness", instructions=INSTRUCTIONS, version="1.0")

    @server.tool(description="OHLCV summary and data-version metadata for a BIST ticker; with "
                 "stats=true, period statistics for [start, end]: total return, maximum "
                 "drawdown with its peak/trough dates, high/low dates, the rally from the low "
                 "(return, sessions), RSI/%B/volume ratio at the high, RSI max/min; "
                 "benchmark='XU100' adds the index return and the excess (abnormal) return; "
                 "`peers` ranks the ticker and peers by total return.")
    def get_stock_history(ticker: str, start: str, end: str, stats: bool = False,
                          benchmark: str | None = None, peers: list[str] | None = None,
                          analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("get_stock_history", analysis_id, ticker=ticker, start=start,
                            end=end, stats=stats, benchmark=benchmark, peers=peers)

    @server.tool(description="Benchmark (XU100) or sector index summary for a period.")
    def get_index_history(index: str, start: str, end: str,
                          analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("get_index_history", analysis_id, index=index, start=start, end=end)

    @server.tool(description="SMA/EMA/RSI/MACD/Bollinger/ATR/KAMA/Supertrend/Ichimoku snapshot.")
    def calculate_indicators(ticker: str, as_of: str,
                             analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("calculate_indicators", analysis_id, ticker=ticker, as_of=as_of)

    @server.tool(description="Historical statistics of one technical event type up to as_of; "
                 "with start/end, counts the events in that period with success/failure and "
                 "strength over `horizons` (1/3/5/10) for all events and for each set of "
                 "combined conditions (e.g. [['rsi_local_trough','volume_high'], "
                 "['supertrend_bearish','below_cloud']]). Scan modes (event_type): "
                 "'condition_scan' lists the days where all `rules` hold (e.g. ['rsi_below_30',"
                 "'low_below_bb_lower'], ['rsi_above_80']) merged into dated events with "
                 "forward returns over `horizons` (1-60) and per `segments` "
                 "[{name,start,end}]; 'bb_squeeze' finds the narrowest Bollinger bandwidth "
                 "periods and the breakout after each (direction, false breakout, returns); "
                 "'rsi_bearish_divergence' / 'rsi_bullish_divergence' list pivot-based RSI "
                 "divergence candidates and the pivots.")
    def detect_reversal_events(ticker: str, event_type: EventType, as_of: str, horizon: int = 5,
                               start: str | None = None, end: str | None = None,
                               horizons: list[int] | None = None,
                               condition_sets: list[list[str]] | None = None,
                               rules: list[str] | None = None,
                               segments: list[dict[str, str]] | None = None,
                               direction: str = "up", pivot: int = 5,
                               squeeze_pct: float = 10.0,
                               analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("detect_reversal_events", analysis_id, ticker=ticker,
                            event_type=event_type, as_of=as_of, horizon=horizon, start=start,
                            end=end, horizons=horizons, condition_sets=condition_sets,
                            rules=rules, segments=segments, direction=direction, pivot=pivot,
                            squeeze_pct=squeeze_pct)

    @server.tool(description="Support/resistance zones from confirmed pivots.")
    def find_support_resistance(ticker: str, as_of: str, tolerance_atr: float = 0.5,
                                analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("find_support_resistance", analysis_id, ticker=ticker, as_of=as_of,
                            tolerance_atr=tolerance_atr)

    @server.tool(description="Leave-one-out peer returns, lag score and rank for a ticker; with "
                 "`peers`, ranks an ad-hoc group against its median return over `window` "
                 "sessions ending at as_of.")
    def rank_sector_relative_strength(as_of: str, ticker: str | None = None, window: int = 20,
                                      peers: list[str] | None = None,
                                      analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("rank_sector_relative_strength", analysis_id, ticker=ticker,
                            as_of=as_of, window=window, peers=peers)

    @server.tool(description="Weekday return pattern with date-clustered significance; with "
                 "condition_days/outcome_days, a weekly sequence (e.g. Mon-Tue-Wed down then "
                 "Thu-Fri up) in sample [start, end] and out of sample [oos_start, oos_end].")
    def test_weekday_pattern(ticker: str, start: str, end: str, weekday: str | None = None,
                             condition_days: list[str] | None = None,
                             condition_sign: str = "down",
                             outcome_days: list[str] | None = None, outcome_sign: str = "up",
                             oos_start: str | None = None, oos_end: str | None = None,
                             analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("test_weekday_pattern", analysis_id, ticker=ticker, start=start,
                            end=end, weekday=weekday, condition_days=condition_days,
                            condition_sign=condition_sign, outcome_days=outcome_days,
                            outcome_sign=outcome_sign, oos_start=oos_start, oos_end=oos_end)

    @server.tool(description="Point-in-time financial metrics of the latest public report; "
                 "with start/end, every report made public (KAP) in that period.")
    def get_fundamental_metrics(ticker: str, as_of: str | None = None, start: str | None = None,
                                end: str | None = None,
                                analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("get_fundamental_metrics", analysis_id, ticker=ticker, as_of=as_of,
                            start=start, end=end)

    @server.tool(description="YTD/QoQ fundamental changes of the latest public report; with "
                 "start/end, per-report EBITDA margin and net debt/EBITDA changes plus 1/5/20-"
                 "session returns after each KAP disclosure versus XU100 and the sector basket; "
                 "include_momentum adds the pre-disclosure trend (20-session return, RSI) and "
                 "a naive split of each reaction into that drift and the rest.")
    def calculate_fundamental_change(ticker: str, as_of: str | None = None,
                                     start: str | None = None, end: str | None = None,
                                     include_price_reaction: bool = True,
                                     include_momentum: bool = False,
                                     analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("calculate_fundamental_change", analysis_id, ticker=ticker,
                            as_of=as_of, start=start, end=end,
                            include_price_reaction=include_price_reaction,
                            include_momentum=include_momentum)

    @server.tool(description="FX, TCMB policy rate, Fed target and CPI known at as_of; with "
                 "start/end, the path of USD/TRY, EUR/TRY, policy rate (decisions), Fed and CPI "
                 "over the period, and with `ticker` the stock's historical co-movement with "
                 "USD/TRY (correlation, beta, up-day shares).")
    def get_macro_context(as_of: str | None = None, start: str | None = None,
                          end: str | None = None, ticker: str | None = None,
                          analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("get_macro_context", analysis_id, as_of=as_of, start=start, end=end,
                            ticker=ticker)

    @server.tool(description="Timestamped, legally accessible news/disclosure metadata.")
    def get_news_events(as_of: str, ticker: str | None = None, topic: str | None = None,
                        lookback_days: int = 30, analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("get_news_events", analysis_id, as_of=as_of, ticker=ticker,
                            topic=topic, lookback_days=lookback_days)

    @server.tool(description="Transcript-derived topics/claims/stance with claim verification.")
    def get_speech_features(as_of: str, video_id: str | None = None,
                            analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("get_speech_features", analysis_id, as_of=as_of, video_id=video_id)

    @server.tool(description="Backtest a strategy variant (A-D) with t+1 execution and costs; "
                 "with strategy='catch_up' and `peers`, test whether past laggards of the group "
                 "closed their gap within `horizons` sessions (hit rate, false positives); "
                 "with strategy='rule', a long-only rule on `ticker`: `entry_rules` (all true "
                 "at the close -> buy next open), exit after `hold_days` and/or when "
                 "`exit_rules` hold (sell next open), costs on each side, run per `periods` "
                 "[{name,start,end}] (e.g. in-sample / out-of-sample) with trades, win rate, "
                 "net return, Sharpe, max drawdown, buy-and-hold and the best trade's share.")
    def run_backtest(start: str, end: str, variant: str | None = None,
                     tickers: list[str] | None = None, strategy: str | None = None,
                     peers: list[str] | None = None, ticker: str | None = None,
                     window: int = 20, horizons: list[int] | None = None,
                     min_gap: float = 0.03, require_strong_sector: bool = False,
                     entry_rules: list[str] | None = None,
                     exit_rules: list[str] | None = None, hold_days: int | None = None,
                     periods: list[dict[str, str]] | None = None,
                     analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("run_backtest", analysis_id, variant=variant, start=start, end=end,
                            tickers=tickers, strategy=strategy, peers=peers, ticker=ticker,
                            window=window, horizons=horizons, min_gap=min_gap,
                            require_strong_sector=require_strong_sector,
                            entry_rules=entry_rules, exit_rules=exit_rules,
                            hold_days=hold_days, periods=periods)

    @server.tool(description="Risk and data-quality gate for the analysis bundle.")
    def check_data_quality(ticker: str, as_of: str, requires_fundamentals: bool = False,
                           analysis_id: str | None = None) -> dict[str, Any]:
        return service.call("check_data_quality", None, ticker=ticker, as_of=as_of,
                            analysis_id=analysis_id,
                            requires_fundamentals=requires_fundamentals)

    @server.tool(description="Observed context and committed evidence for an analysis id.")
    def build_evidence_bundle(analysis_id: str, ticker: str, as_of: str,
                              gate_status: str | None = None) -> dict[str, Any]:
        return service.call("build_evidence_bundle", None, analysis_id=analysis_id,
                            ticker=ticker, as_of=as_of, gate_status=gate_status)

    return server


def main() -> None:  # pragma: no cover - needs the real frozen dataset
    from bist_harness.tools.context import load_tool_context

    build_server(ToolService(load_tool_context())).run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
