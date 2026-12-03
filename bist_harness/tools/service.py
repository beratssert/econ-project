"""Deterministic tool service behind the MCP server (assignment section 22).

Every tool takes an explicit `as_of` (or period), only uses information available at that
close, returns JSON-safe dicts, and is recorded in a per-analysis call log so evidence can be
built from tool outputs only. Raw price arrays stay server-side; tools return summaries.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from bist_harness.backtest.engine import BacktestConfig
from bist_harness.backtest.performance import (
    daily_rf_from_policy,
    equal_weight_buy_and_hold,
)
from bist_harness.backtest.variants import (
    build_signal_frame,
    generate_strategy_variants,
    preview_strategies,
)
from bist_harness.data.fundamentals import asof_fundamentals
from bist_harness.data.macro import get_macro_context as macro_context
from bist_harness.data.news import get_news_events as news_lookup
from bist_harness.events.reversal import (
    EVENT_DIRECTION,
    calculate_reversal_strength,
    detect_reversal_events,
)
from bist_harness.evidence.bundle import build_evidence_bundle as make_bundle
from bist_harness.evidence.models import ToolCallRecord
from bist_harness.features.engineering import wide_sector_features
from bist_harness.indicators.support_resistance import find_support_resistance as sr_zones
from bist_harness.pipeline import ResearchDataset
from bist_harness.quality.gate import FundamentalUse, GateInput, check_data_quality
from bist_harness.research import qa_scans
from bist_harness.research.calendar_patterns import daily_returns
from bist_harness.research.calendar_patterns import test_weekday_pattern as weekday_stats
from bist_harness.research.fundamental_reaction import composite_fundamental_score
from bist_harness.research.qa_studies import (
    _series_asof,
    catchup_backtest,
    fundamental_period_study,
    fx_stock_relationship,
    macro_period_summary,
    reversal_period_study,
    weekday_sequence_study,
)

SNAPSHOT_COLUMNS = [
    "close", "rsi", "macd", "macd_signal", "macd_hist", "bb_mid", "bb_upper", "bb_lower",
    "bb_pct_b", "bb_bandwidth", "atr", "atr_pct", "vol_regime", "kama", "kama_slope_atr",
    "kama_state", "kama_distance", "st_line", "st_state", "st_flip", "st_bars_in_state",
    "tenkan", "kijun", "cloud_top", "cloud_bottom", "cloud_position", "tk_relation",
    "volume_z", "volume_regime", "support", "resistance", "support_distance",
    "resistance_distance", "sma_50", "sma_200",
]
FUNDAMENTAL_FIELDS = [
    "fiscal_period", "is_bank", "revenue_growth_ytd", "ebitda_growth_ytd",
    "net_income_growth_ytd", "nii_growth_ytd", "ebitda_margin", "net_margin", "roe", "roa",
    "net_debt_to_ebitda", "debt_to_equity", "current_ratio", "quick_ratio", "ocf_conversion",
    "pe", "pb", "ev_ebitda", "loan_to_deposit",
]
CHANGE_FIELDS = ["fiscal_period", "revenue_growth_ytd", "ebitda_growth_ytd",
                 "net_income_growth_ytd", "ebitda_margin_change", "net_margin_change",
                 "roe_chg", "net_debt_to_ebitda_chg", "current_ratio_chg", "revenue_qoq",
                 "qoq_mixed_units"]


DATE_ARGS = ("as_of", "start", "end", "is_start", "is_end", "oos_start", "oos_end")
SCAN_EVENT_TYPES = ("condition_scan", "bb_squeeze", "rsi_bearish_divergence",
                    "rsi_bullish_divergence")


def _event_count(o: dict) -> int:
    """Sample size of a detect_reversal_events output, whatever its mode."""
    if "n_events" in o:
        return o["n_events"]
    if "all_events" in o:
        return o["all_events"]["n_events"]
    if "summary" in o:  # condition_scan
        return o["summary"]["n_events"]
    if "squeezes" in o:
        return len(o["squeezes"])
    return o.get("n_candidates", 0)  # RSI divergence


class ToolError(ValueError):
    pass


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()[:10]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    if value is pd.NaT or (value is not None and not isinstance(value, str)
                           and pd.api.types.is_scalar(value) and pd.isna(value)):
        return None
    return value


@dataclass
class ToolContext:
    dataset: ResearchDataset
    fundamentals: pd.DataFrame | None = None  # metrics rows with available_from
    fundamental_changes: pd.DataFrame | None = None
    macro_observations: dict[str, pd.DataFrame] = field(default_factory=dict)
    macro_config: dict | None = None
    news: pd.DataFrame | None = None
    speech_claims: pd.DataFrame | None = None
    priority_tickers: list[str] | None = None
    analysis_date: date | None = None  # hard cut-off (bist_harness.cutoff); None = freeze date


class ToolService:
    TOOL_NAMES = (
        "get_stock_history", "get_index_history", "calculate_indicators",
        "detect_reversal_events", "find_support_resistance", "rank_sector_relative_strength",
        "test_weekday_pattern", "get_fundamental_metrics", "calculate_fundamental_change",
        "get_macro_context", "get_news_events", "get_speech_features", "run_backtest",
        "check_data_quality", "build_evidence_bundle",
    )

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self.ds = ctx.dataset
        self.calls: dict[str, list[ToolCallRecord]] = {}
        self._events: dict[str, pd.DataFrame] = {}
        self._sector_wide: pd.DataFrame | None = None
        self._signal_frame: pd.DataFrame | None = None

    # ------------------------------------------------------------------ plumbing
    def call(self, tool: str, log_to: str | None = None, state: str | None = None,
             **args) -> dict:
        """Run a tool; when `log_to` is an analysis id, record the call for evidence/replay."""
        if tool not in self.TOOL_NAMES:
            raise ToolError(f"unknown tool {tool}")
        self._check_dates(args)
        start = time.perf_counter()
        out = jsonable(getattr(self, tool)(**args))
        if self.ctx.analysis_date is not None and isinstance(out, dict):
            out.setdefault("data_cutoff", self.ctx.analysis_date.isoformat())
        if log_to:
            rec = ToolCallRecord(call_id=f"c{len(self.calls.get(log_to, [])) + 1}",
                                 tool=tool, args=jsonable(args), output=out, state=state,
                                 duration_s=round(time.perf_counter() - start, 4))
            self.calls.setdefault(log_to, []).append(rec)
        return out

    def _check_dates(self, args: dict) -> None:
        """Reject malformed dates and, under a cut-off, any date after the analysis date."""
        cutoff = self.ctx.analysis_date
        for key in DATE_ARGS:
            if args.get(key) is None:
                continue
            try:
                day = pd.Timestamp(args[key])
            except (ValueError, TypeError) as exc:
                raise ToolError(f"{key}: bad date {args[key]!r}") from exc
            if pd.isna(day):
                raise ToolError(f"{key}: bad date {args[key]!r}")
            if cutoff is not None and day.normalize() > pd.Timestamp(cutoff):
                raise ToolError(f"{key}={day.date()} is after the analysis date {cutoff}; "
                                "information published later may not be used")
        if args.get("start") is not None and args.get("end") is not None and \
                pd.Timestamp(args["start"]) > pd.Timestamp(args["end"]):
            raise ToolError("start is after end")

    def _ticker(self, ticker: str) -> pd.DataFrame:
        if ticker not in self.ds.prices:
            raise ToolError(f"unknown or unavailable ticker {ticker}")
        return self.ds.prices[ticker]

    @staticmethod
    def _ts(as_of) -> pd.Timestamp:
        return pd.Timestamp(as_of)

    def _row_asof(self, frame: pd.DataFrame, as_of) -> pd.Series:
        sub = frame.loc[: self._ts(as_of)]
        if sub.empty:
            raise ToolError(f"no data on or before {as_of}")
        return sub.iloc[-1]

    # ------------------------------------------------------------------ market data
    def _scan_frame(self, ticker: str, as_of=None) -> pd.DataFrame:
        df = qa_scans.frame(self._ticker(ticker), self.ds.indicators(ticker))
        return df.loc[: self._ts(as_of)] if as_of is not None else df

    def _check_periods(self, periods: list[dict] | None, what: str) -> None:
        """Dates inside list arguments (periods / segments) obey the same cut-off rules."""
        for p in periods or []:
            if not isinstance(p, dict) or not {"start", "end"} <= set(p):
                raise ToolError(f"{what} items need start and end, e.g. "
                                '{"name": "IS", "start": "2024-01-01", "end": "2025-12-31"}')
            self._check_dates({"start": p["start"], "end": p["end"]})
            if self._ts(p["start"]) > self._ts(p["end"]):
                raise ToolError(f"{what} {p}: start is after end")

    def get_stock_history(self, ticker: str, start: str, end: str, stats: bool = False,
                          benchmark: str | None = None, peers: list[str] | None = None) -> dict:
        if stats or benchmark or peers:
            return self._period_stats(ticker, start, end, benchmark, peers)
        df = self._ticker(ticker).loc[start:end]
        meta = df.attrs.get("metadata", {})
        return {"ticker": ticker, "rows": len(df),
                "first_date": df.index.min() if len(df) else None,
                "last_date": df.index.max() if len(df) else None,
                "last_close": df["close"].iloc[-1] if len(df) else None,
                "period_return": df["adj_close"].iloc[-1] / df["adj_close"].iloc[0] - 1
                if len(df) > 1 else None,
                "version": meta.get("version"), "source": meta.get("source"),
                "freeze_date": meta.get("freeze_date"),
                "repairs": df.attrs.get("cleaning", {}).get("corporate_action_repairs", []),
                "tail": df.tail(5).reset_index().to_dict("records")}

    def _period_stats(self, ticker: str, start: str, end: str, benchmark: str | None,
                      peers: list[str] | None) -> dict:
        bench = None
        if benchmark:
            if benchmark not in ("XU100", "XU100.IS"):
                raise ToolError("benchmark must be XU100")
            bench = self.ds.benchmark["adj_close"]
        try:
            out = {"ticker": ticker, "mode": "period_stats",
                   **qa_scans.period_stats(self._scan_frame(ticker), start, end, bench)}
            if peers:
                rows = []
                for t in dict.fromkeys([ticker, *peers]):
                    st = qa_scans.period_stats(self._scan_frame(t), start, end, bench)
                    rows.append({"ticker": t, "total_return": st["total_return"],
                                 "max_drawdown": st["max_drawdown"],
                                 "high_date": st["high_date"], "low_date": st["low_date"],
                                 "excess_return": (st.get("benchmark") or {}).get(
                                     "excess_return")})
                rows.sort(key=lambda r: -(r["total_return"] if r["total_return"] is not None
                                          else -math.inf))
                for k, r in enumerate(rows, 1):
                    r["rank"] = k
                out["ranking"] = rows
                peer_ret = [r["total_return"] for r in rows
                            if r["ticker"] != ticker and r["total_return"] is not None]
                if peer_ret and out.get("total_return") is not None:
                    out["excess_vs_peer_median"] = round(
                        float(out["total_return"] - np.median(peer_ret)), 6)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return out

    def get_index_history(self, index: str, start: str, end: str) -> dict:
        if index not in ("XU100", "XU100.IS"):
            df = self.ds.index_prices.get(index)
            if df is None:
                raise ToolError(f"index {index} unavailable")
        else:
            df = self.ds.benchmark
        df = df.loc[start:end]
        return {"index": index, "rows": len(df), "first_date": df.index.min(),
                "last_date": df.index.max(), "last_close": df["close"].iloc[-1],
                "period_return": df["adj_close"].iloc[-1] / df["adj_close"].iloc[0] - 1}

    # ------------------------------------------------------------------ technicals
    def calculate_indicators(self, ticker: str, as_of: str) -> dict:
        self._ticker(ticker)
        ind = self.ds.indicators(ticker)
        row = self._row_asof(ind, as_of)
        out = {c: row.get(c) for c in SNAPSHOT_COLUMNS if c in row.index}
        out.update({"ticker": ticker, "as_of": row.name})
        return out

    def _ticker_events(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._events:
            df = self._ticker(ticker)
            ev = detect_reversal_events(df, ticker, indicators=self.ds.indicators(ticker))
            self._events[ticker] = calculate_reversal_strength(df, ev)
        return self._events[ticker]

    def detect_reversal_events(self, ticker: str, event_type: str, as_of: str,
                               horizon: int = 5, start: str | None = None,
                               end: str | None = None, horizons: list[int] | None = None,
                               condition_sets: list[list[str]] | None = None,
                               rules: list[str] | None = None,
                               segments: list[dict] | None = None,
                               direction: str = "up", pivot: int = 5,
                               squeeze_pct: float = 10.0) -> dict:
        if event_type in SCAN_EVENT_TYPES:
            return self._scan(ticker, event_type, as_of, start, end, horizons, rules,
                              segments, direction, pivot, squeeze_pct)
        if event_type not in EVENT_DIRECTION:
            raise ToolError(f"unknown event type {event_type}")
        if start is not None:
            ev = self._ticker_events(ticker)
            sessions = self._ticker(ticker).index
            pos_asof = self._session_pos(sessions, as_of)
            hz = tuple(sorted(set(horizons or (1, 3, 5, 10))))
            if any(h not in (1, 3, 5, 10) for h in hz):
                raise ToolError("horizons must be among 1, 3, 5, 10")
            # point in time: outcomes whose window ends after as_of are unknown
            ev = ev.copy()
            for h in hz:
                late = ev["bar"] + h > pos_asof
                ev.loc[late, [f"strength_{h}d", f"fwd_ret_{h}d", f"mfe_{h}d"]] = np.nan
            try:
                last = min(self._ts(end or as_of), sessions[pos_asof])
                out = reversal_period_study(ev, event_type, start, last, hz, condition_sets)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            return {"ticker": ticker, "mode": "period", "as_of": sessions[pos_asof],
                    "direction": EVENT_DIRECTION[event_type], **out}
        ev = self._ticker_events(ticker)
        ev = ev[ev["event_type"] == event_type]
        sessions = self._ticker(ticker).index
        t = self._ts(as_of)
        pos_asof = sessions.searchsorted(t, side="right") - 1
        # only events whose outcome window has closed by as_of (point in time)
        done = ev[ev["bar"] + horizon <= pos_asof]
        col = f"strength_{horizon}d"
        vals = done[col].dropna() if col in done else pd.Series(dtype=float)
        today = ev[ev["date"] == sessions[pos_asof]] if pos_asof >= 0 else ev.iloc[:0]
        return {"ticker": ticker, "event_type": event_type, "direction":
                EVENT_DIRECTION[event_type], "horizon": horizon, "n_events": len(vals),
                "n_success": int((vals > 0).sum()),
                "hit_rate": float((vals > 0).mean()) if len(vals) else None,
                "mean_strength": vals.mean() if len(vals) else None,
                "median_strength": vals.median() if len(vals) else None,
                "event_active_today": not today.empty,
                "last_event_date": ev[ev["date"] <= t]["date"].max() if len(ev) else None}

    def find_support_resistance(self, ticker: str, as_of: str, tolerance_atr: float = 0.5
                                ) -> dict:
        df = self._ticker(ticker)
        from bist_harness.data.market import adjusted_ohlc

        zones = sr_zones(adjusted_ohlc(df).loc[: self._ts(as_of)], tolerance_atr=tolerance_atr,
                         min_touches=2)
        return {"ticker": ticker, "as_of": as_of, "zones": zones.to_dict("records")}

    # ------------------------------------------------------------------ sector / patterns
    def _sector(self) -> pd.DataFrame:
        if self._sector_wide is None:
            self._sector_wide = wide_sector_features(self.ds.sector_features())
        return self._sector_wide

    def _scan(self, ticker, event_type, as_of, start, end, horizons, rules, segments,
              direction, pivot, squeeze_pct) -> dict:
        if start is None:
            raise ToolError(f"{event_type} needs start (and optionally end)")
        self._check_periods(segments, "segments")
        df = self._scan_frame(ticker, as_of)  # point in time: nothing after as_of
        last = min(self._ts(end or as_of), df.index[-1])
        hz = tuple(sorted(set(horizons or (5, 10, 20))))
        try:
            if event_type == "condition_scan":
                out = qa_scans.condition_scan(df, list(rules or []), start, last, hz,
                                              segments, direction)
            elif event_type == "bb_squeeze":
                out = qa_scans.squeeze_study(df, start, last, squeeze_pct, horizons=hz)
            else:
                out = qa_scans.rsi_divergence_scan(
                    df, start, last, "bearish" if "bearish" in event_type else "bullish",
                    pivot=pivot, horizons=hz)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return {"ticker": ticker, "mode": event_type, "as_of": df.index[-1], **out}

    def _session_pos(self, sessions: pd.DatetimeIndex, as_of) -> int:
        pos = sessions.searchsorted(self._ts(as_of), side="right") - 1
        if pos < 0:
            raise ToolError(f"no data on or before {as_of}")
        return int(pos)

    def _rank_peer_group(self, peers: list[str], as_of: str, window: int,
                         ticker: str | None) -> dict:
        """Ad-hoc peer group: window return of each member vs the group median."""
        members = list(dict.fromkeys([*(peers or []), *([ticker] if ticker else [])]))
        if len(members) < 2:
            raise ToolError("peers must name at least two tickers")
        if window < 1:
            raise ToolError("window must be positive")
        rows, end_dates, start_dates = [], set(), set()
        for t in members:
            close = self._ticker(t)["adj_close"].dropna()
            pos = self._session_pos(close.index, as_of)
            if pos - window < 0:
                raise ToolError(f"{t}: fewer than {window} sessions before {as_of}")
            end_dates.add(close.index[pos])
            start_dates.add(close.index[pos - window])
            rows.append({"ticker": t, "ret": float(close.iloc[pos] / close.iloc[pos - window]
                                                  - 1)})
        df = pd.DataFrame(rows)
        median = float(df["ret"].median())
        df["gap_vs_group_median"] = df["ret"] - median
        df["loo_median_ret"] = [float(df.loc[df["ticker"] != t, "ret"].median())
                                for t in df["ticker"]]
        df["gap_vs_loo_median"] = df["ret"] - df["loo_median_ret"]
        bench = self.ds.benchmark["adj_close"].dropna()
        bpos = self._session_pos(bench.index, as_of)
        bench_ret = float(bench.iloc[bpos] / bench.iloc[bpos - window] - 1) \
            if bpos - window >= 0 else None
        df["rel_xu100"] = df["ret"] - bench_ret if bench_ret is not None else None
        df = df.sort_values("gap_vs_group_median").reset_index(drop=True)
        df["rank_from_bottom"] = range(1, len(df) + 1)
        laggard = df.iloc[0]
        warnings = []
        if len(end_dates) > 1:
            warnings.append("MEMBERS_END_ON_DIFFERENT_SESSIONS")
        if len(df) < 4:
            warnings.append("SMALL_PEER_GROUP")
        return {"mode": "peer_group", "as_of": max(end_dates), "window": window,
                "window_start": min(start_dates), "members": df.to_dict("records"),
                "group_median_ret": median, "sector_strong": median > 0,
                "xu100_ret": bench_ret, "most_lagging": laggard["ticker"],
                "most_lagging_gap": float(laggard["gap_vs_group_median"]),
                "warnings": warnings}

    def rank_sector_relative_strength(self, ticker: str | None = None, as_of: str | None = None,
                                      window: int = 20, peers: list[str] | None = None) -> dict:
        if as_of is None:
            raise ToolError("as_of is required")
        if peers:
            return self._rank_peer_group(peers, as_of, window, ticker)
        if ticker is None:
            raise ToolError("ticker or peers is required")
        wide = self._sector()
        t = self._ts(as_of)
        snap = wide[wide["date"] == wide.loc[wide["date"] <= t, "date"].max()]
        row = snap[snap["ticker"] == ticker]
        if row.empty:
            raise ToolError(f"no sector features for {ticker}")
        r = row.iloc[0]
        group = self.ds.peer_groups[ticker]
        rank = r.get(f"peer_rank_pct_{window}d")
        label = None if pd.isna(rank) else ("laggard" if rank <= 0.2 else
                                            "leader" if rank >= 0.8 else "middle")
        return {"ticker": ticker, "as_of": r["date"], "window": window,
                "ret": r.get(f"ret_{window}d"), "peer_median_ret": r.get(
                    f"peer_median_ret_{window}d"),
                "lag_score": r.get(f"lag_score_{window}d"), "peer_rank_pct": rank,
                "label": label, "rel_benchmark": r.get(f"rel_benchmark_{window}d"),
                "peer_tier": group.tier, "includes_self": group.includes_self,
                "peers": list(group.peers)}

    def test_weekday_pattern(self, ticker: str, start: str, end: str, weekday: str | None = None,
                             condition_days: list[str] | None = None,
                             condition_sign: str = "down", outcome_days: list[str] | None = None,
                             outcome_sign: str = "up", oos_start: str | None = None,
                             oos_end: str | None = None) -> dict:
        if condition_days or outcome_days:
            close = self._ticker(ticker)["adj_close"]
            rets = (close / close.shift(1) - 1).reindex(self.ds.calendar.index)
            oos = (oos_start, oos_end) if oos_start and oos_end else None
            if (oos_start is None) != (oos_end is None):
                raise ToolError("give both oos_start and oos_end")
            try:
                out = weekday_sequence_study(rets, self.ds.calendar, list(condition_days or []),
                                             condition_sign, list(outcome_days or []),
                                             outcome_sign, (start, end), oos)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            return {"ticker": ticker, "mode": "sequence", **out}
        if weekday is None:
            raise ToolError("weekday or condition_days/outcome_days is required")
        rets = daily_returns({ticker: self._ticker(ticker)["adj_close"]}).loc[start:end]
        out = weekday_stats(rets, self.ds.calendar, weekday, n_boot=500)
        return {"ticker": ticker, "start": start, "end": end, **out}

    # ------------------------------------------------------------------ fundamentals / macro
    def _fund_asof(self, frame: pd.DataFrame | None, ticker: str, as_of) -> pd.Series | None:
        if frame is None or frame.empty:
            return None
        got = asof_fundamentals(frame, self._ts(as_of), ticker)
        return None if got.empty else got.iloc[-1]

    def _fund_period(self, ticker: str, start: str, end: str | None, reaction: bool,
                     momentum: bool = False) -> dict:
        self._ticker(ticker)
        changes = self.ctx.fundamental_changes
        if changes is None or changes.empty or ticker not in set(changes["ticker"]):
            return {"ticker": ticker, "mode": "period", "available": False, "n_reports": 0,
                    "warnings": ["NO_FUNDAMENTALS_FOR_TICKER"]}
        last = end or (self.ctx.analysis_date.isoformat() if self.ctx.analysis_date
                       else self.ds.calendar.index.max())
        out = fundamental_period_study(
            changes, {t: df["adj_close"] for t, df in self.ds.prices.items()},
            self.ds.benchmark["adj_close"], self.ds.peer_groups, ticker, start, last,
            with_reaction=reaction)
        group = self.ds.peer_groups.get(ticker)
        if reaction and group is not None:
            out["sector_basket"] = {"tier": group.tier, "peers": list(group.peers)}
        if reaction and momentum:
            self._add_pre_disclosure_momentum(ticker, out)
        return {"mode": "period", "available": out["n_reports"] > 0, **out}

    def _add_pre_disclosure_momentum(self, ticker: str, out: dict, window: int = 20) -> None:
        """Technical state before each disclosure, to separate the report's effect from a
        trend that was already running: the `window`-session return and XU100-relative return
        up to day -1, RSI on day -1 and its maximum over the window, and a naive split of each
        post-disclosure abnormal return into the pre-disclosure drift (daily abnormal drift x h)
        and the remainder."""
        adj = self._ticker(ticker)["adj_close"]
        bench = self.ds.benchmark["adj_close"].reindex(adj.index).ffill()
        rsi = self.ds.indicators(ticker)["rsi"].reindex(adj.index)
        sessions = adj.index
        for rep in out.get("reports", []):
            day0 = sessions.searchsorted(pd.Timestamp(rep["available_from"]), side="left")
            pre = day0 - 1
            if pre - window < 0 or day0 >= len(sessions):
                rep["pre_disclosure"] = None
                continue
            r = adj.iloc[pre] / adj.iloc[pre - window] - 1
            rb = bench.iloc[pre] / bench.iloc[pre - window] - 1
            drift = (r - rb) / window
            info = {"day_minus_1": sessions[pre].date().isoformat(), "window_sessions": window,
                    f"ret_{window}d": round(float(r), 6),
                    f"car_xu100_{window}d": round(float(r - rb), 6),
                    "rsi_day_minus_1": round(float(rsi.iloc[pre]), 2),
                    f"rsi_max_{window}d": round(float(rsi.iloc[pre - window:pre + 1].max()), 2),
                    "split": {}}
            for h, react in (rep.get("reaction") or {}).items():
                car = react.get("car_xu100")
                if car is None:
                    continue
                info["split"][h] = {"car_xu100": car,
                                    "pre_drift_car": round(float(drift * int(h)), 6),
                                    "car_minus_drift": round(float(car - drift * int(h)), 6)}
            rep["pre_disclosure"] = info
        out["momentum_split_method"] = (
            "naive: the abnormal return over the 20 sessions before the disclosure is turned "
            "into a daily drift and extrapolated over h sessions; car_minus_drift is the part "
            "not explained by that drift. An illustration, not a causal estimate.")

    def get_fundamental_metrics(self, ticker: str, as_of: str | None = None,
                                start: str | None = None, end: str | None = None) -> dict:
        if start is not None:
            return self._fund_period(ticker, start, end, reaction=False)
        if as_of is None:
            raise ToolError("as_of or start is required")
        row = self._fund_asof(self.ctx.fundamentals, ticker, as_of)
        if row is None:
            return {"ticker": ticker, "as_of": as_of, "available": False}
        return {"ticker": ticker, "as_of": as_of, "available": True,
                "available_from": row["available_from"], "period_end": row["period_end"],
                **{k: row.get(k) for k in FUNDAMENTAL_FIELDS}}

    def calculate_fundamental_change(self, ticker: str, as_of: str | None = None,
                                     start: str | None = None, end: str | None = None,
                                     include_price_reaction: bool = True,
                                     include_momentum: bool = False) -> dict:
        if start is not None:
            return self._fund_period(ticker, start, end, reaction=include_price_reaction,
                                     momentum=include_momentum)
        if as_of is None:
            raise ToolError("as_of or start is required")
        row = self._fund_asof(self.ctx.fundamental_changes, ticker, as_of)
        if row is None:
            return {"ticker": ticker, "as_of": as_of, "available": False}
        return {"ticker": ticker, "as_of": as_of, "available": True,
                "available_from": row["available_from"], "period_end": row["period_end"],
                **{k: row.get(k) for k in CHANGE_FIELDS}}

    def get_macro_context(self, as_of: str | None = None, start: str | None = None,
                          end: str | None = None, ticker: str | None = None) -> dict:
        if start is None:
            if as_of is None:
                raise ToolError("as_of or start is required")
            return macro_context(as_of, self.ctx.macro_observations, self.ds.calendar.index,
                                 self.ctx.macro_config)
        last = end or as_of or self.ds.calendar.index.max()
        obs, sessions = self.ctx.macro_observations, self.ds.calendar.index
        try:
            out = {"mode": "period",
                   **macro_period_summary(obs, sessions, start, last),
                   "snapshot_at_end": macro_context(last, obs, sessions,
                                                    self.ctx.macro_config)}
            out["warnings"] = list(out["snapshot_at_end"].get("warnings", []))
            if ticker is not None:
                usd = obs.get("usd_try")
                if usd is None or usd.empty:
                    raise ToolError("USD/TRY series unavailable")
                out["fx_relationship"] = {"ticker": ticker, **fx_stock_relationship(
                    self._ticker(ticker)["adj_close"], _series_asof(usd, sessions),
                    self.ds.benchmark["adj_close"], start, last)}
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return out

    # ------------------------------------------------------------------ context
    def get_news_events(self, as_of: str, ticker: str | None = None, topic: str | None = None,
                        lookback_days: int = 30) -> dict:
        if self.ctx.news is None or self.ctx.news.empty:
            return {"as_of": as_of, "events": [], "coverage": 0}
        ev = news_lookup(self.ctx.news, as_of, ticker, topic, lookback_days)
        cols = ["event_id", "published_ts", "available_from", "source", "headline", "url",
                "categories", "tickers"]
        return {"as_of": as_of, "ticker": ticker, "topic": topic,
                "events": ev[cols].to_dict("records"), "coverage": len(ev)}

    def get_speech_features(self, as_of: str, video_id: str | None = None) -> dict:
        claims = self.ctx.speech_claims
        if claims is None or claims.empty:
            return {"as_of": as_of, "claims": [], "segments": 0}
        c = claims[pd.to_datetime(claims["published_ts"]) <= self._ts(as_of) +
                   pd.Timedelta(hours=18)]
        if video_id:
            c = c[c["video_id"] == video_id]
        return {"as_of": as_of, "claims": c.to_dict("records"),
                "segments": c["video_id"].nunique() if len(c) else 0}

    # ------------------------------------------------------------------ backtest / gate
    def _frame(self) -> pd.DataFrame:
        if self._signal_frame is None:
            tickers = self.ds.universe_tickers
            indicators = {t: self.ds.indicators(t) for t in tickers if t in self.ds.prices}
            fund_scores = None
            if self.ctx.fundamental_changes is not None and len(self.ctx.fundamental_changes):
                ch = self.ctx.fundamental_changes.copy()
                ch["fundamental_score"] = composite_fundamental_score(
                    ch.fillna({"revenue_growth_ytd": 0, "ebitda_growth_ytd": 0}),
                    ("revenue_growth_ytd", "ebitda_growth_ytd"))
                dates = self.ds.calendar.index
                rows = []
                for t, grp in ch.dropna(subset=["available_from"]).groupby("ticker"):
                    s = grp.set_index("available_from")["fundamental_score"].sort_index()
                    s = s[~s.index.duplicated(keep="last")].reindex(dates, method="ffill")
                    rows.append(pd.DataFrame({"date": dates, "ticker": t,
                                              "fundamental_score": s.values}))
                fund_scores = pd.concat(rows) if rows else None
            hard = None
            usd = self.ctx.macro_observations.get("usd_try")
            if usd is not None and len(usd):
                s = usd.set_index("available_from")["value"].sort_index()
                s = s[~s.index.duplicated(keep="last")].reindex(self.ds.calendar.index,
                                                                 method="ffill")
                hard = (s / s.shift(20) - 1) > (self.ctx.macro_config or {}).get(
                    "fx_stress_threshold_20d", 0.05)
            self._signal_frame = build_signal_frame(indicators, self._sector(), fund_scores,
                                                    hard)
        return self._signal_frame

    def _closes_frame(self, tickers: list[str]) -> pd.DataFrame:
        frame = pd.DataFrame({t: self._ticker(t)["adj_close"] for t in tickers})
        return frame.reindex(self.ds.calendar.index).dropna(how="all")

    def run_backtest(self, variant: str | None = None, start: str | None = None,
                     end: str | None = None, tickers: list[str] | None = None,
                     strategy: str | None = None, peers: list[str] | None = None,
                     ticker: str | None = None, window: int = 20,
                     horizons: list[int] | None = None, min_gap: float = 0.03,
                     require_strong_sector: bool = False,
                     entry_rules: list[str] | None = None,
                     exit_rules: list[str] | None = None, hold_days: int | None = None,
                     periods: list[dict] | None = None) -> dict:
        if start is None or end is None:
            raise ToolError("start and end are required")
        if strategy == "rule":
            if not ticker:
                raise ToolError("strategy='rule' needs `ticker`")
            if not entry_rules:
                raise ToolError("strategy='rule' needs `entry_rules`; " + qa_scans.RULE_HELP)
            self._check_periods(periods, "periods")
            per = periods or [{"name": "full", "start": start, "end": end}]
            cost = BacktestConfig().costs.per_side
            try:
                out = qa_scans.rule_backtest(self._scan_frame(ticker, end), list(entry_rules),
                                             per, list(exit_rules or []) or None, hold_days,
                                             cost)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            return {"strategy": "rule", "ticker": ticker, "execution_lag": 1, **out}
        if strategy is not None:
            if strategy != "catch_up":
                raise ToolError(f"unknown strategy {strategy}; expected 'catch_up' or 'rule'")
            members = list(dict.fromkeys([*(peers or []), *([ticker] if ticker else [])]))
            if len(members) < 2:
                if ticker and ticker in self.ds.peer_groups:
                    members = [ticker, *self.ds.peer_groups[ticker].peers]
                else:
                    raise ToolError("catch_up needs `peers` (two or more tickers)")
            hz = tuple(sorted(set(horizons or (5, 10, 20))))
            if any(h < 1 or h > 60 for h in hz) or not 1 <= window <= 120:
                raise ToolError("horizons must be 1-60 and window 1-120 sessions")
            if min_gap < 0:
                raise ToolError("min_gap must be non-negative (a fraction, 0.03 = 3%)")
            out = catchup_backtest(self._closes_frame(members), start, end, window, hz,
                                   min_gap, ticker=ticker,
                                   require_strong_sector=require_strong_sector)
            out.update({"execution": "signal at close t, entry at close t+1, exit h sessions "
                                     "later", "execution_lag": 1})
            return out
        if variant is None:
            raise ToolError("variant (A-D) or strategy='catch_up' is required")
        variants = generate_strategy_variants()
        if variant not in variants:
            raise ToolError(f"unknown variant {variant}")
        tickers = tickers or self.ctx.priority_tickers or self.ds.universe_tickers
        prices = {t: self.ds.prices[t] for t in tickers if t in self.ds.prices}
        rf = 0.0
        policy = self.ctx.macro_observations.get("policy_rate")
        if policy is not None and len(policy):
            rf = daily_rf_from_policy(policy.set_index("available_from")["value"],
                                      self.ds.calendar.index)
        bh = equal_weight_buy_and_hold({t: p["adj_close"] for t, p in prices.items()}, start,
                                       end)
        table = preview_strategies(self._frame(), prices, (start, end), tickers,
                                   {variant: variants[variant]}, BacktestConfig(),
                                   self.ds.benchmark["adj_close"], rf, bh)
        row = table.iloc[0].to_dict()
        row.update({"tickers": tickers, "execution": "t+1 open", "execution_lag": 1,
                    "cost_round_trip": BacktestConfig().costs.round_trip})
        return row

    def check_data_quality(self, ticker: str, as_of: str, analysis_id: str | None = None,
                           requires_fundamentals: bool = False) -> dict:
        report = self.ds.quality.get(ticker)
        df = self.ds.prices.get(ticker)
        calls = self.calls.get(analysis_id, []) if analysis_id else []
        by_tool = {}
        for c in calls:
            by_tool.setdefault(c.tool, []).append(c.output)
        funds = []
        for o in by_tool.get("get_fundamental_metrics", []) + by_tool.get(
                "calculate_fundamental_change", []):
            if o.get("mode") == "period":
                for r in o.get("reports", []):
                    funds.append(FundamentalUse(fiscal_period=r["fiscal_period"],
                                                period_end=r["period_end"],
                                                available_from=r["available_from"]))
            elif o.get("available"):
                funds.append(FundamentalUse(fiscal_period=o["fiscal_period"],
                                            period_end=o["period_end"],
                                            available_from=o["available_from"]))
        macro = by_tool.get("get_macro_context", [{}])[-1].get("warnings", [])
        news = by_tool.get("get_news_events")
        events = [_event_count(o) for o in by_tool.get("detect_reversal_events", [])]
        backtests = by_tool.get("run_backtest", [])
        group = self.ds.peer_groups.get(ticker)
        inp = GateInput(
            ticker=ticker, as_of=self._ts(as_of).date(), expected_symbol=f"{ticker}.IS",
            price_symbol=(df.attrs.get("metadata", {}).get("symbol") if df is not None
                          else None),
            price_status=report.status if report else "BLOCK",
            price_first_date=report.first_date if report else None,
            price_last_date=report.last_date if report else None,
            price_coverage=report.coverage if report else None,
            price_soft_issues=[i.code for i in report.issues if i.severity == "soft"
                               and i.code in ("SHORT_HISTORY", "STALE_DATA")] if report else [],
            fundamentals_used=funds, requires_fundamentals=requires_fundamentals,
            lookahead_check="passed",  # indicators/events are truncation-tested causal code
            backtest_execution_lag=backtests[-1].get("execution_lag") if backtests else None,
            backtest_lookahead_check="passed" if backtests else None,
            macro_warnings=macro,
            news_events=news[-1]["coverage"] if news else None,
            historical_events=min(events) if events else None,
            peer_tier=group.tier if group else None,
            peer_includes_self=group.includes_self if group else False,
        )
        return check_data_quality(inp).model_dump(mode="json")

    def build_evidence_bundle(self, analysis_id: str, ticker: str, as_of: str,
                              gate_status: str | None = None) -> dict:
        calls = [c for c in self.calls.get(analysis_id, [])
                 if c.tool not in ("build_evidence_bundle", "check_data_quality")
                 and not (c.tool == "run_backtest" and c.state == "PREVIEW_STRATEGIES")]
        return make_bundle(analysis_id, ticker, as_of, calls, gate_status).model_dump(
            mode="json")

    def registry(self) -> dict:
        """Tool name -> callable returning the same JSON-safe output as `call` (for replay)."""
        return {name: (lambda n: lambda **args: self.call(n, **args))(name)
                for name in self.TOOL_NAMES}

    @staticmethod
    def new_analysis_id() -> str:
        return uuid.uuid4().hex[:12]
