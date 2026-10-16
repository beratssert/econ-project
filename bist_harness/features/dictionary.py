"""Generate the data dictionary (assignment section 36) from the code's own schemas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bist_harness.data.fundamentals import ALL_COLUMNS as FUNDAMENTAL_COLUMNS
from bist_harness.data.macro import load_macro_config
from bist_harness.data.news import REQUIRED as NEWS_REQUIRED
from bist_harness.data.speech import Claim, TranscriptSegment
from bist_harness.events.reversal import EVENT_DIRECTION, STATE_COLUMNS
from bist_harness.features.registry import feature_table
from bist_harness.memory.decision_log import DecisionRecord

TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"


def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def build_data_dictionary() -> str:
    sections = [
        "# Data Dictionary", "", f"Team: {TEAM}", "",
        "Every structured and unstructured feature used by the harness. Generated from the "
        "code (`python scripts/build_data_dictionary.py`). All features are point-in-time: a "
        "value at date t uses only information available at the close of t.", "",
        "## Engineered and technical features", "", _md(feature_table()), "",
    ]
    fund = pd.DataFrame({"column": FUNDAMENTAL_COLUMNS})
    fund["meaning"] = fund["column"].map(lambda c: (
        "YTD value from the current report" if c.endswith("_ytd")
        else "prior-year YTD comparative from the same report" if c.endswith("_ytd_prev")
        else "balance-sheet value at period end (TRY mn; shares in mn)"
        if c in ("total_assets", "total_equity", "total_debt", "cash", "current_assets",
                 "current_liabilities", "inventories", "shares_outstanding", "loans",
                 "deposits")
        else {"ticker": "BIST ticker", "fiscal_period": "YYYYQn cumulative period",
              "period_end": "period end date", "disclosure_ts": "KAP disclosure timestamp",
              "is_bank": "bank (BDDK format) flag", "source_url": "KAP link",
              "entered_by": "team member initials", "notes": "free text"}.get(c, "")))
    sections += ["## Manual fundamentals CSV (Fintables/KAP)", "", _md(fund), ""]
    macro = load_macro_config()["series"]
    sections += ["## Macro series", "", _md(pd.DataFrame([
        {"series": k, "source": v["source"], "code": v.get("code") or v.get("path"),
         "frequency": v["frequency"], "release_rule": v["release_rule"],
         "description": v["description"]} for k, v in macro.items()])), ""]
    sections += ["## Technical event records", "",
                 "Each record: ticker, date, event_type, direction, bar, market state at the "
                 "event (" + ", ".join(STATE_COLUMNS) + "), outcomes fwd_ret_{1,3,5,10}d and "
                 "success_{h}d (NaN beyond the data), strength/MFE/MAE and market-adjusted "
                 "abn_strength_{h}d.", "",
                 _md(pd.DataFrame(sorted(EVENT_DIRECTION.items()),
                                  columns=["event_type", "direction"])), ""]
    sections += ["## News metadata", "", "Required: " + ", ".join(NEWS_REQUIRED) +
                 "; derived: tickers, sectors, categories, macro_topics, available_from.", "",
                 "## Speech features", "",
                 "Transcript segment fields: " + ", ".join(TranscriptSegment.model_fields) +
                 ". Claim fields: " + ", ".join(Claim.model_fields) +
                 "; claim status: verified | contradicted | unverifiable | opinion.", ""]
    sections += ["## Decision log record (section 28)", "",
                 ", ".join(DecisionRecord.model_fields), ""]
    return "\n".join(sections)


def write_data_dictionary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_data_dictionary())
    return path
