"""Quarterly fundamentals: manual CSV loader and point-in-time disclosure alignment.

Data are entered by hand from Fintables / KAP into data/manual/fundamentals/*.csv. Turkish
companies report cumulative (year-to-date) figures; under TMS 29 every report restates the
prior-year comparative column in current purchasing power, so each row stores both the YTD
value and the same report's prior-year YTD comparative.

Point-in-time rule: a report becomes usable at the close of `available_from`, the first
session whose close (18:00 Istanbul) is after the KAP disclosure timestamp. Analyses at date t
may only use rows with available_from <= t.
"""

from __future__ import annotations

from datetime import date, time
from pathlib import Path

import pandas as pd

from bist_harness.settings import DATA_DIR, FUNDAMENTAL_START

FUNDAMENTALS_DIR = DATA_DIR / "manual" / "fundamentals"
SESSION_CLOSE = time(18, 0)
FIRST_PERIOD_END = date(2024, 12, 31)  # first TMS 29-consistent period used (2024 Q4)

KEY_COLUMNS = ["ticker", "fiscal_period", "period_end", "disclosure_ts", "is_bank"]
FLOW_METRICS = ["revenue", "ebitda", "net_income", "operating_cf", "net_interest_income"]
FLOW_COLUMNS = [f"{m}_ytd{suffix}" for m in FLOW_METRICS for suffix in ("", "_prev")]
STOCK_COLUMNS = [
    "total_assets", "total_equity", "total_debt", "cash", "current_assets",
    "current_liabilities", "inventories", "shares_outstanding", "loans", "deposits",
]
META_COLUMNS = ["source_url", "entered_by", "notes"]
ALL_COLUMNS = KEY_COLUMNS + FLOW_COLUMNS + STOCK_COLUMNS + META_COLUMNS
NUMERIC_COLUMNS = FLOW_COLUMNS + STOCK_COLUMNS
REQUIRED_NON_BANK = ["revenue_ytd", "ebitda_ytd", "net_income_ytd", "total_equity"]
REQUIRED_BANK = ["net_income_ytd", "total_equity", "total_assets"]


class FundamentalDataError(ValueError):
    pass


def write_template(path: Path = FUNDAMENTALS_DIR / "TEMPLATE.csv") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=ALL_COLUMNS).to_csv(path, index=False)
    return path


def _validate(df: pd.DataFrame, source: str) -> None:
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise FundamentalDataError(f"{source}: missing columns {missing}")
    bad_period = ~df["fiscal_period"].astype(str).str.fullmatch(r"\d{4}Q[1-4]")
    if bad_period.any():
        bad = df.loc[bad_period, "fiscal_period"].tolist()
        raise FundamentalDataError(f"{source}: bad fiscal_period {bad}")
    early = df["disclosure_ts"].dt.normalize() <= df["period_end"]
    if early.any():
        rows = df.loc[early, ["ticker", "fiscal_period"]].values.tolist()
        raise FundamentalDataError(f"{source}: disclosure not after period end for {rows}")
    dupes = df.duplicated(["ticker", "fiscal_period", "disclosure_ts"])
    if dupes.any():
        raise FundamentalDataError(f"{source}: duplicate rows {df.loc[dupes, 'ticker'].tolist()}")
    for is_bank, required in ((False, REQUIRED_NON_BANK), (True, REQUIRED_BANK)):
        subset = df[df["is_bank"] == is_bank]
        for col in required:
            if col in subset and subset[col].isna().any():
                kind = "bank" if is_bank else "non-bank"
                raise FundamentalDataError(f"{source}: {col} missing for {kind} rows")


def load_fundamentals(
    paths: list[Path] | None = None, directory: Path = FUNDAMENTALS_DIR
) -> pd.DataFrame:
    """Load and validate all fundamental CSVs (TEMPLATE.csv is ignored)."""
    files = paths if paths is not None else sorted(
        p for p in Path(directory).glob("*.csv") if p.name != "TEMPLATE.csv"
    )
    frames = []
    for path in files:
        df = pd.read_csv(path, dtype={"ticker": str, "fiscal_period": str})
        for col in ALL_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        df["period_end"] = pd.to_datetime(df["period_end"])
        df["disclosure_ts"] = pd.to_datetime(df["disclosure_ts"])
        df["is_bank"] = df["is_bank"].astype(str).str.lower().isin(["true", "1", "yes"])
        df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
        _validate(df, Path(path).name)
        df["source_file"] = Path(path).name
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=ALL_COLUMNS + ["source_file"])
    out = pd.concat(frames, ignore_index=True)
    dupes = out.duplicated(["ticker", "fiscal_period", "disclosure_ts"])
    if dupes.any():
        raise FundamentalDataError("duplicate rows across files")
    out = out[out["period_end"] >= pd.Timestamp(FIRST_PERIOD_END)]
    return out.sort_values(["ticker", "disclosure_ts"]).reset_index(drop=True)


def align_financial_disclosure_dates(
    fundamentals: pd.DataFrame, sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """Add `available_from`: first session whose 18:00 close is after the disclosure.

    A disclosure at or after 18:00, or on a non-trading day, becomes usable at the next
    session's close. `available_from` is also day 0 of post-disclosure event windows.
    """
    sessions = pd.DatetimeIndex(sessions).sort_values()
    out = fundamentals.copy()
    avail = []
    for ts in out["disclosure_ts"]:
        day = ts.normalize()
        same_day_ok = day in sessions and ts.time() < SESSION_CLOSE
        pos = sessions.searchsorted(day, side="left" if same_day_ok else "right")
        avail.append(sessions[pos] if pos < len(sessions) else pd.NaT)
    out["available_from"] = pd.DatetimeIndex(avail)
    return out


def asof_fundamentals(
    aligned: pd.DataFrame, as_of: date | pd.Timestamp, ticker: str | None = None
) -> pd.DataFrame:
    """Latest report per ticker that was public at the close of `as_of`."""
    t = pd.Timestamp(as_of)
    known = aligned[aligned["available_from"].notna() & (aligned["available_from"] <= t)]
    if ticker is not None:
        known = known[known["ticker"] == ticker]
    latest = known.sort_values(["available_from", "disclosure_ts"]).groupby("ticker").tail(1)
    return latest.reset_index(drop=True)


def point_in_time_panel(aligned: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """For every (date, ticker) the latest report available at that date's close."""
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates)}).sort_values("date")
    frames = []
    for ticker, grp in aligned.dropna(subset=["available_from"]).groupby("ticker"):
        right = grp.sort_values("available_from")
        merged = pd.merge_asof(left, right, left_on="date", right_on="available_from",
                               direction="backward")
        merged["ticker"] = ticker
        frames.append(merged)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).dropna(subset=["available_from"])


def in_fundamental_window(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["available_from"] >= pd.Timestamp(FUNDAMENTAL_START)]
