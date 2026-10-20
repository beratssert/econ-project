"""Macro and contextual evidence integration report (assignment section 36).

    python scripts/run_context_report.py   # writes reports/macro_context_integration.md
"""

from __future__ import annotations

import pandas as pd

from bist_harness.data.calendar import xist_calendar
from bist_harness.data.macro import get_macro_context, load_macro_config, load_macro_observations
from bist_harness.data.news import extract_news_events, load_news_events, news_coverage
from bist_harness.features.engineering import macro_feature_panel
from bist_harness.settings import PROJECT_ROOT
from bist_harness.universe import load_universe

TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"


def md(df: pd.DataFrame) -> str:
    view = df.copy()
    for c in view.columns:
        if pd.api.types.is_float_dtype(view[c]):
            view[c] = view[c].round(3)
        elif pd.api.types.is_datetime64_any_dtype(view[c]):
            view[c] = view[c].dt.strftime("%Y-%m-%d")
    return view.to_markdown(index=False)


def test_window_note(panel: pd.DataFrame) -> str:
    test = panel.loc["2025-01-01":]
    n = int(test["fx_stress"].sum())
    peak = test["usd_try_chg_20d"].max()
    if n == 0:
        return (f"No stress session occurs in the 2025-01-01 → freeze test window (largest "
                f"20-session USD/TRY change {peak:.1%}), which is why variants C and D are "
                "identical in `reports/backtest_results.md`.")
    return f"{n} stress sessions fall in the test window (largest 20-session change {peak:.1%})."


def main() -> None:
    cal = xist_calendar()
    sessions = cal.index
    config = load_macro_config()
    obs = load_macro_observations(sessions, config)
    panel = macro_feature_panel(obs, sessions)
    panel["usd_try_chg_20d"] = panel["usd_try"] / panel["usd_try"].shift(20) - 1
    panel["fx_stress"] = panel["usd_try_chg_20d"] > config["fx_stress_threshold_20d"]
    cpi = obs["cpi_index"].set_index("obs_date")["value"]
    cpi_yoy = (cpi / cpi.shift(12) - 1) * 100

    monthly = panel.resample("ME").last()
    monthly["cpi_yoy_latest_public"] = [
        get_macro_context(d, obs, sessions, config)["values"].get("cpi_yoy")
        for d in monthly.index]
    monthly["real_policy_rate"] = monthly["policy_rate"] - monthly["cpi_yoy_latest_public"]
    timeline = monthly[["usd_try", "eur_try", "policy_rate", "fed_upper",
                        "cpi_yoy_latest_public", "real_policy_rate"]].reset_index()
    timeline = timeline[timeline["date"] >= "2020-01-01"]

    lags = []
    for name, frame in obs.items():
        d = (frame["available_from"] - frame["obs_date"]).dt.days
        lags.append({"series": name, "source": config["series"][name]["source"],
                     "release_rule": config["series"][name]["release_rule"],
                     "observations": len(frame), "median_lag_days": d.median(),
                     "max_lag_days": d.max()})

    stress = panel[panel["fx_stress"]]
    stress_by_year = stress.groupby(stress.index.year).size().rename("fx_stress_sessions")
    episodes = []
    if len(stress):
        grp = (stress.index.to_series().diff().dt.days > 5).cumsum()
        for _, g in stress.groupby(grp.values):
            episodes.append({"start": g.index.min(), "end": g.index.max(), "sessions": len(g),
                             "max_usd_try_chg_20d": g["usd_try_chg_20d"].max()})

    universe = load_universe(include_peer_pool=False)
    raw = load_news_events()
    news_lines = ["_No news metadata collected._"]
    if len(raw):
        tagged = extract_news_events(raw, universe, sessions)
        cov = news_coverage(tagged, universe["ticker"].tolist(), "2025-01-01", "2026-10-16")
        cats = tagged.explode("categories")["categories"].value_counts().rename_axis(
            "category").reset_index(name="events")
        sparse = cov[cov < 3]
        news_lines = [
            f"{len(tagged)} KAP disclosures for the 30 universe stocks between "
            f"{tagged['published_ts'].min():%Y-%m-%d} and {tagged['published_ts'].max():%Y-%m-%d}"
            " (warrant/certificate/fund notices removed as noise).", "",
            "Events per ticker:", "",
            md(cov.rename_axis("ticker").reset_index(name="events")
               .sort_values("events", ascending=False)), "",
            "Rule-based categories (one event can have several or none):", "",
            md(cats), "",
            f"Tickers with fewer than 3 events trigger the SPARSE_NEWS soft warning: "
            f"{', '.join(sparse.index) or 'none'}.", "",
            "Keyword tagging is deliberately simple and transparent, which has visible limits: "
            "most 'rates' events are coupon/interest notices of bank and brokerage debt "
            "issues rather than monetary-policy news, and many disclosures (general meetings, "
            "valuation reports) carry no category. Categories are context labels, never "
            "inputs to a decision rule.",
        ]

    lines = [
        "# Macro and contextual evidence integration", "", f"Team: {TEAM}", "",
        "Educational research output; not investment advice.", "",
        "## Point-in-time macro layer", "",
        "Each observation is usable only from `available_from`, the first session at whose "
        "close it was public: FX the same day (TCMB indicative rates ~15:30), the policy rate "
        "from its effective date (decision announced the day before), the Fed target range "
        "from its effective date, and TUIK CPI for month M from the 3rd of month M+1. "
        "CPI uses the chained 2025=100 series TP.TUKFIY2025.GENEL because the 2003=100 series "
        "was archived in January 2026.", "",
        md(pd.DataFrame(lags)), "",
        "## Monthly timeline (values known at each month end)", "",
        md(timeline), "",
        "## FX stress regime (USD/TRY 20-session change > 5%)", "",
        "This flag is the macro hard-risk rule used by strategy variant D and by the evidence "
        "builder (`macro_hard_risk`).", "",
        md(stress_by_year.reset_index().rename(columns={"index": "year"})) if len(stress)
        else "_none_", "",
        "Episodes:", "", md(pd.DataFrame(episodes)) if episodes else "_none_", "",
        test_window_note(panel), "",
        "## News layer (KAP disclosure metadata)", "", *news_lines, "",
        "News is context, never a numerical input: the evidence builder only adds a count of "
        "timestamped events, original headlines and links are kept, and a news item becomes "
        "usable at the close of the first session after its publication time.", "",
        "## Speech layer", "",
        "The transcript pipeline (`bist_harness/data/speech.py`) extracts topics, claims, stance "
        "and uncertainty with the LLM and verifies every numeric claim against deterministic "
        "tools (verified / contradicted / unverifiable / opinion). The instructor-approved video "
        "list was not available when the dataset was frozen, so the layer is demonstrated only "
        "on a synthetic fixture and no expert commentary enters any committed evidence. This is "
        "a stated limitation (the Q&A allows a small-scale speech component).", "",
        f"CPI YoY history used: {cpi_yoy.dropna().index.min():%Y-%m} to "
        f"{cpi_yoy.dropna().index.max():%Y-%m}.",
    ]
    out = PROJECT_ROOT / "reports" / "macro_context_integration.md"
    out.write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
