"""Run the pre-registered scenario families on train, validation and (once) test.

Protocol: thresholds come from config/hypotheses.yaml and are not tuned. Train (2020-2023) is
the discovery period, validation (2024) a first out-of-sample check, and the test window
(2025-01-01 .. freeze) is opened through TestWindowGuard exactly once per family.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from bist_harness.events.reversal import calculate_reversal_strength, detect_reversal_events
from bist_harness.research.calendar_patterns import daily_returns, evaluate_calendar, oos_stability
from bist_harness.research.fundamental_reaction import (
    CAR_COLS,
    CHANGE_METRICS,
    build_reaction_panel,
    clustered_ols,
    evaluate_fundamental_reaction,
    fundamental_vs_technical,
    group_reaction_table,
    valuation_change,
)
from bist_harness.research.preregistration import TestWindowGuard, load_hypotheses
from bist_harness.research.reversal_study import (
    add_market_adjusted_strength,
    band_summary,
    evaluate_reversal,
    market_regimes,
    regime_breakdown,
    single_vs_combined,
)
from bist_harness.research.sector import (
    apply_family_fdr,
    attach_outcomes,
    catchup_signals,
    evaluate_catchup,
    false_positives,
    forward_relative_returns,
    thin_signals,
)
from bist_harness.settings import TEST, TRAIN, VALIDATION

PERIODS = {"train": TRAIN, "validation": VALIDATION}
TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"


@dataclass
class ResearchInputs:
    sessions: pd.DatetimeIndex
    calendar: pd.DataFrame
    sector_long: pd.DataFrame
    outcomes: pd.DataFrame
    events: pd.DataFrame
    returns: pd.DataFrame
    benchmark_close: pd.Series
    regimes: pd.DataFrame
    tickers: list[str] = field(default_factory=list)
    fund_panel: pd.DataFrame | None = None
    fund_metrics: pd.DataFrame | None = None


def prepare_fundamental_inputs(inp: ResearchInputs, ds, metrics: pd.DataFrame,
                               changes: pd.DataFrame, basis: dict[str, str]) -> ResearchInputs:
    """Attach the Scenario 4 disclosure panel (needs the manual fundamentals)."""
    tickers = sorted(set(changes["ticker"]) & set(ds.prices))
    inp.fund_panel = build_reaction_panel(
        changes, ds.closes(), ds.benchmark["adj_close"], ds.peer_groups,
        {t: ds.indicators(t) for t in tickers}, basis)
    inp.fund_metrics = metrics
    return inp


def prepare_inputs(ds, tickers: list[str] | None = None) -> ResearchInputs:
    tickers = tickers or [t for t in ds.universe_tickers if t in ds.prices]
    sector_long = ds.sector_features(windows=(5, 10, 20))
    outcomes = forward_relative_returns(ds.closes(), ds.peer_groups, horizons=(5, 10, 20))
    frames = []
    for t in tickers:
        df = ds.prices[t]
        ev = detect_reversal_events(df, t, indicators=ds.indicators(t))
        frames.append(calculate_reversal_strength(df, ev))
    bench = ds.benchmark["adj_close"]
    events = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(events):
        events = add_market_adjusted_strength(events, bench)
    returns = daily_returns({t: ds.prices[t]["adj_close"] for t in tickers})
    return ResearchInputs(ds.calendar.index, ds.calendar, sector_long, outcomes, events,
                          returns, bench, market_regimes(bench), tickers)


def _fdr(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    return apply_family_fdr(table, alpha=alpha) if len(table) else table


def family_tables(inp: ResearchInputs, family: str, period: tuple, n_boot: int = 1000,
                  alpha: float = 0.10) -> dict[str, pd.DataFrame]:
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    if family == "F1":
        main = _fdr(evaluate_catchup(inp.sector_long, inp.outcomes, inp.sessions,
                                     windows=(5, 10, 20), horizons=(5, 10, 20), period=period,
                                     n_boot=n_boot), alpha)
        sig = catchup_signals(inp.sector_long, 20)
        sig = sig[(sig["date"] >= lo) & (sig["date"] <= hi)]
        ev = attach_outcomes(thin_signals(sig, inp.sessions, 10), inp.outcomes, 10)
        ev = ev.dropna(subset=["fwd_rel"])
        fp = false_positives(ev).head(15)[["date", "ticker", "lag_score", "peer_median_ret",
                                          "fwd_rel"]]
        by_tier = ev.groupby("peer_tier")["fwd_rel"].agg(["count", "mean", "median"])
        return {"main": main, "false_positives": fp, "by_peer_tier": by_tier.reset_index()}
    if family == "F2":
        rets = inp.returns.loc[lo:hi]
        main = _fdr(evaluate_calendar(rets, inp.calendar, inp.benchmark_close, period=period,
                                      n_boot=n_boot), alpha)
        no_holiday = evaluate_calendar(rets, inp.calendar, inp.benchmark_close, period=period,
                                       n_boot=n_boot, exclude_half_days=True,
                                       exclude_post_holiday=True)
        return {"main": main, "excluding_half_days_and_post_holiday":
                no_holiday[["hypothesis", "n", "mean", "p_cluster_bootstrap"]]}
    if family == "F4":
        return fundamental_tables(inp, period, alpha)
    if family == "F3":
        main = _fdr(evaluate_reversal(inp.events, period=period, n_boot=n_boot), alpha)
        bands = band_summary(inp.events, horizons=(1, 3, 5, 10), period=period)
        combo = single_vs_combined(inp.events, "bb_lower_touch",
                                   ["rsi_local_trough", "volume_high", "kama_flattening"], 5,
                                   period=period)
        regimes = regime_breakdown(inp.events, inp.regimes, 5, period=period)
        return {"main": main, "band_summary": bands, "single_vs_combined": combo,
                "regime_breakdown": regimes}
    raise ValueError(family)


def fundamental_tables(inp: ResearchInputs, period: tuple, alpha: float = 0.10,
                       n_perm: int = 2000) -> dict[str, pd.DataFrame]:
    if inp.fund_panel is None or inp.fund_panel.empty:
        raise ValueError("Scenario 4 needs prepare_fundamental_inputs (manual fundamentals)")
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    panel = inp.fund_panel[(inp.fund_panel["available_from"] >= lo)
                           & (inp.fund_panel["available_from"] <= hi)].copy()
    main = evaluate_fundamental_reaction(panel, n_perm)
    main = apply_family_fdr(main, p_col="p_permutation", alpha=alpha) if len(main) else main
    core = panel[(~panel["is_bank"]) & (panel["reporting_basis"] == "tms29")].copy()
    core["revenue_tercile"] = pd.qcut(core["revenue_growth_ytd"].rank(method="first"), 3,
                                      labels=["low", "mid", "high"])
    slopes = []
    for metric in CHANGE_METRICS:
        for col in ("car_xu100_20d", "car_sector_20d"):
            res = clustered_ols(core[col], core[metric], core["disclosure_week"])
            slopes.append({"metric": metric, "outcome": col, **res})
    panel["group"] = panel["reporting_basis"].where(~panel["is_bank"], "bank")
    by_basis = panel.groupby("group")[list(CAR_COLS)].mean().reset_index()
    by_basis.insert(1, "n", panel.groupby("group").size().values)
    events = panel[["ticker", "fiscal_period", "available_from", "reporting_basis",
                    "revenue_growth_ytd", "ebitda_margin_change", "net_debt_to_ebitda_chg",
                    "technical_weak", "car_xu100_1d", "car_xu100_5d", "car_xu100_20d",
                    "car_sector_20d"]].sort_values(["ticker", "available_from"])
    tables = {
        "main": main,
        "car_by_revenue_tercile": group_reaction_table(
            core, "revenue_tercile", ("car_xu100_1d", "car_xu100_5d", "car_xu100_20d",
                                      "car_sector_20d")),
        "clustered_ols_slopes": pd.DataFrame(slopes),
        "fundamental_vs_technical": fundamental_vs_technical(core, "composite_score",
                                                             "technical_weak"),
        "car_by_reporting_basis": by_basis,
        "disclosure_events": events,
    }
    if inp.fund_metrics is not None:
        tables["valuation_at_disclosure_vs_20d_later"] = valuation_change(
            core, inp.fund_metrics).dropna(subset=["pe"])
    return tables


def run_family(inp: ResearchInputs, family: str, guard: TestWindowGuard | None,
               open_test: bool, n_boot: int = 1000) -> dict[str, dict[str, pd.DataFrame]]:
    alpha = load_hypotheses().attrs["fdr_alpha"]
    results = {} if family == "F4" else {  # F4 data exist only in the test window
        name: family_tables(inp, family, period, n_boot, alpha)
        for name, period in PERIODS.items()}
    if open_test and guard is not None:
        record = guard.open(family, f"{family} held-out evaluation")
        results["test"] = family_tables(inp, family, TEST, n_boot, alpha)
        results["test"]["access"] = pd.DataFrame([record.__dict__])
    return results


ROBUSTNESS = {
    "F2": "multi-day pattern outcomes minus each ticker's unconditional mean k-day return",
    "F3": "event strength measured against XU100 over the same window (market-adjusted)",
}


def robustness_tables(inp: ResearchInputs, family: str, period: tuple, n_boot: int = 1000,
                      alpha: float = 0.10) -> dict[str, pd.DataFrame]:
    """Drift-adjusted versions of the main tables (post-hoc robustness, not pre-registered)."""
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    if family == "F2":
        main = evaluate_calendar(inp.returns.loc[lo:hi], inp.calendar, inp.benchmark_close,
                                 period=period, n_boot=n_boot, drift_adjusted=True)
    elif family == "F3":
        main = evaluate_reversal(inp.events, period=period, n_boot=n_boot,
                                 measure="abn_strength")
    else:
        raise ValueError(f"no robustness variant for {family}")
    return {"main_adjusted": _fdr(main, alpha)}


def run_robustness(inp: ResearchInputs, family: str, guard: TestWindowGuard, reason: str,
                   n_boot: int = 1000) -> dict[str, dict[str, pd.DataFrame]]:
    """Adjusted tables for all periods; the test look is logged as a post-hoc repeat."""
    alpha = load_hypotheses().attrs["fdr_alpha"]
    results = {name: robustness_tables(inp, family, period, n_boot, alpha)
               for name, period in PERIODS.items()}
    record = guard.open(family, f"{family} robustness", repeat_reason=reason)
    results["test"] = robustness_tables(inp, family, TEST, n_boot, alpha)
    results["test"]["access"] = pd.DataFrame([record.__dict__])
    return results


def append_robustness_section(family: str, results: dict, path: Path, reason: str) -> Path:
    lines = ["", "## Post-hoc robustness check (not pre-registered)", "",
             f"Adjustment: {ROBUSTNESS[family]}. Reason: {reason}. The test window was opened a "
             "second time for this check; the access is logged and marked post-hoc, so these "
             "test results are exploratory.", ""]
    for period in ("train", "validation", "test"):
        lines += [f"### {period.title()} (adjusted)", "",
                  _table(results[period]["main_adjusted"], MAIN_COLS), ""]
    lines += ["Test window access record:", "", _table(results["test"]["access"]), ""]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def _table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df is None or len(df) == 0:
        return "_no rows_"
    view = (df[[c for c in cols if c in df.columns]] if cols else df).copy()
    for col in view.columns:
        if pd.api.types.is_datetime64_any_dtype(view[col]):
            view[col] = view[col].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].round(4)
    return view.to_markdown(index=False)


MAIN_COLS = ["hypothesis", "lookback", "horizon", "event_type", "alternative", "n",
             "effective_n", "mean", "median", "hit_rate", "hit_ci_low", "hit_ci_high",
             "mean_ci_low", "mean_ci_high", "p_cluster_bootstrap", "q_value", "fdr_reject",
             "false_positive_rate", "median_catch_up", "p_random_baseline", "mean_after_cost",
             "small_sample"]

METHOD_NOTES = {
    "F1": ("Laggard: bottom 20% of the leave-one-out peer group over the lookback while the "
           "peer median return is positive. Outcome: forward return minus the peer median "
           "forward return. Signals thinned to non-overlapping events per ticker (cooldown = "
           "horizon); inference with day-clustered bootstrap, random same-size baseline and "
           "Benjamini-Hochberg FDR within the family. False positives are laggards that kept "
           "underperforming."),
    "F2": ("Close-to-close adjusted returns of the 30-stock universe. Weekday tests compare a "
           "weekday with the ticker's other days (a strong day mechanically mirrors onto the "
           "others). Sequences use trading days and are broken by multi-day closures; only "
           "full five-day weeks are used for weekday sequences. Tradable patterns are also "
           "shown after a 0.5% round-trip cost. Sensitivity: half days and post-holiday "
           "sessions removed."),
    "F4": ("Disclosure events of the 14 priority tickers (2024Q4-2026Q2, TMS 29 period). Day "
           "0 = first session whose close follows the KAP disclosure; CAR[0,+h] = return from "
           "the close of day -1 to day +h minus XU100 or the leave-one-out sector basket. Main "
           "tests use non-bank TMS 29 reporters only; nominal reporters (USD/EUR functional "
           "currency) and the bank are shown separately. Two-group permutation tests, "
           "Benjamini-Hochberg FDR within the family, OLS with standard errors clustered by "
           "disclosure week. All fundamentals lie in the 2025+ test window, so there is no "
           "separate holdout: results are exploratory and descriptive."),
    "F3": ("Events from detect_reversal_events; strength = forward return x direction "
           "(bearish events succeed when price falls). Events thinned to non-overlapping "
           "windows per ticker and type; day-clustered inference; H3.2/H3.3 compare combined "
           "conditions against the remaining events of the same type (permutation test). "
           "Regimes: XU100 above/below its 50-day SMA; 20-day XU100 volatility above/below "
           "its trailing median."),
}

TITLES = {"F4": "Scenario 4 — Quarterly Fundamentals and Post-Disclosure Price Reaction",
          "F1": "Scenario 1 — Sector Laggard / Catch-Up",
          "F2": "Scenario 2 — Weekday and Multi-Day Patterns",
          "F3": "Scenario 3 — Technical Reversal Patterns"}


def write_family_report(family: str, results: dict, path: Path, notes: str = "") -> Path:
    lines = [f"# {TITLES[family]}", "", f"Team: {TEAM}", "",
             "Educational research output; historical evidence only, not investment advice.",
             "", "## Method", "", METHOD_NOTES[family], "", notes, ""]
    for period in ("train", "validation", "test"):
        if period not in results:
            note = ("_Not applicable: fundamentals exist only for the TMS 29 period._"
                    if family == "F4" else "_Held-out test window not opened yet._")
            lines += [f"## {period.title()}", "", note, ""]
            continue
        lines += [f"## {period.title()}", ""]
        for name, df in results[period].items():
            if name == "access":
                lines += ["Test window access record:", "", _table(df), ""]
                continue
            lines += [f"### {name.replace('_', ' ').title()}", "",
                      _table(df, MAIN_COLS if name == "main" and family != "F4" else None),
                      ""]
    if "test" in results and "train" in results and family == "F2":
        lines += ["## Out-of-sample stability (train → test)", "",
                  _table(oos_stability(results["train"]["main"], results["test"]["main"])), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path
