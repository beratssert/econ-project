"""Audit of the manually entered fundamentals.

1. Consistency checks (disclosure lag, YTD monotonic within a fiscal year, balance-sheet sanity).
2. Comparative ratios: prior-year YTD column of a report divided by the same period's YTD value
   in the previous year's report. Under TMS 29 this equals one CPI restatement factor for every
   company (about 1.31 in 2025-26); companies with a foreign functional currency and banks
   (BDDK) show 1.00. The detected basis is compared with config/universe.yaml.
3. Cross-check against the source KAP PDFs: every reported (non-derived) value must appear in
   the report text in TRY, thousand TRY or million TRY.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

REPORTED_FIELDS = [
    "revenue_ytd", "revenue_ytd_prev", "net_income_ytd", "net_income_ytd_prev",
    "net_interest_income_ytd", "net_interest_income_ytd_prev", "total_assets", "total_equity",
    "current_assets", "current_liabilities", "inventories", "operating_cf_ytd",
    "operating_cf_ytd_prev", "loans", "deposits",
]  # EBITDA and total_debt are derived sums and cannot be matched to one printed number
MAX_LAG_DAYS = 75
TMS29_MIN_RATIO = 1.10
NOMINAL_TOL = 0.02


def consistency_checks(df: pd.DataFrame) -> pd.DataFrame:
    issues = []
    lag = (df["disclosure_ts"] - df["period_end"]).dt.days
    for r, days in zip(df.itertuples(), lag, strict=True):
        if days > MAX_LAG_DAYS:
            issues.append((r.ticker, r.fiscal_period, "LATE_DISCLOSURE", f"{days} days"))
    d = df.assign(year=df["fiscal_period"].str[:4], q=df["fiscal_period"].str[-1].astype(int))
    for (t, y), g in d.sort_values("q").groupby(["ticker", "year"]):
        for col in ("revenue_ytd", "net_interest_income_ytd"):
            s = g[col].dropna()
            if len(s) > 1 and not s.is_monotonic_increasing:
                issues.append((t, y, "YTD_NOT_INCREASING", col))
    nb = df[~df["is_bank"]]
    checks = {
        "EBITDA_ABOVE_REVENUE": nb["ebitda_ytd"] > nb["revenue_ytd"],
        "CURRENT_ASSETS_ABOVE_TOTAL": nb["current_assets"] > nb["total_assets"],
        "INVENTORIES_ABOVE_CURRENT": nb["inventories"] > nb["current_assets"],
    }
    for code, mask in checks.items():
        for r in nb[mask.fillna(False)].itertuples():
            issues.append((r.ticker, r.fiscal_period, code, ""))
    for r in df[df["total_equity"] <= 0].itertuples():
        issues.append((r.ticker, r.fiscal_period, "NON_POSITIVE_EQUITY", ""))
    return pd.DataFrame(issues, columns=["ticker", "period", "code", "detail"])


def comparative_ratios(df: pd.DataFrame) -> pd.DataFrame:
    key = df.drop_duplicates(["ticker", "fiscal_period"], keep="last").set_index(
        ["ticker", "fiscal_period"])
    rows = []
    for r in key.reset_index().itertuples():
        prior = f"{int(r.fiscal_period[:4]) - 1}Q{r.fiscal_period[-1]}"
        if (r.ticker, prior) not in key.index:
            continue
        p = key.loc[(r.ticker, prior)]
        for m in ("revenue", "net_income", "net_interest_income", "ebitda"):
            a, b = getattr(r, f"{m}_ytd_prev"), p[f"{m}_ytd"]
            if pd.notna(a) and pd.notna(b) and b != 0:
                rows.append((r.ticker, r.fiscal_period, m, a / b))
    return pd.DataFrame(rows, columns=["ticker", "period", "metric", "ratio"])


def detect_reporting_basis(ratios: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: 'tms29' (median ratio > 1.10), 'nominal' (~1.00) or 'mixed'."""
    rows = []
    for t, g in ratios.groupby("ticker"):
        med = g["ratio"].median()
        nominal_share = (g["ratio"].sub(1).abs() <= NOMINAL_TOL).mean()
        basis = "nominal" if nominal_share == 1 else "tms29" if med > TMS29_MIN_RATIO and \
            nominal_share == 0 else "mixed"
        rows.append({"ticker": t, "median_ratio": med, "min_ratio": g["ratio"].min(),
                     "max_ratio": g["ratio"].max(), "detected_basis": basis})
    return pd.DataFrame(rows)


def ratio_outliers(ratios: pd.DataFrame, tol: float = 0.05) -> pd.DataFrame:
    """Comparative ratios far from the ticker's own median (possible entry error/restatement)."""
    med = ratios.groupby("ticker")["ratio"].transform("median")
    return ratios[(ratios["ratio"] / med - 1).abs() > tol]


def _number_keys(text: str) -> set[tuple[str, int]]:
    nums = {re.sub(r"\D", "", m.group(0)) for m in re.finditer(
        r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+[.,]\d+|\d{4,}", text)}
    return {(n[:6], len(n)) if len(n) >= 6 else (n, len(n)) for n in nums}


def value_in_text(value: float, keys: set[tuple[str, int]]) -> bool:
    """True if `value` (TRY mn) appears printed in TRY, thousand TRY or million TRY."""
    v = abs(float(value))
    for scale in (1, 1_000, 1_000_000):
        c = str(int(round(v * scale)))
        if len(c) < 6:
            if (c, len(c)) in keys:
                return True
            continue
        head = int(c[:6])
        if any((str(h), len(c)) in keys for h in (head - 1, head, head + 1)):
            return True
    return False


def pdf_crosscheck(df: pd.DataFrame, texts: dict[tuple[str, str], str],
                   fields: list[str] = REPORTED_FIELDS) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        text = texts.get((r.ticker, r.fiscal_period))
        if text is None:
            rows.append((r.ticker, r.fiscal_period, "<no pdf text>", None, None))
            continue
        keys = _number_keys(text)
        for f in fields:
            v = getattr(r, f, None)
            if v is None or pd.isna(v) or v == 0:
                continue
            rows.append((r.ticker, r.fiscal_period, f, float(v), value_in_text(v, keys)))
    return pd.DataFrame(rows, columns=["ticker", "period", "field", "value", "found"])


def extract_pdf_texts(pdf_root: Path, out_dir: Path) -> dict[tuple[str, str], str]:
    """Run `pdftotext -layout` (poppler) on data/kap_raw/<TICKER>/<PERIOD>.pdf."""
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext (poppler) is required for the PDF cross-check")
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = {}
    for pdf in sorted(Path(pdf_root).glob("*/*.pdf")):
        target = out_dir / f"{pdf.parent.name}_{pdf.stem}.txt"
        if not target.exists():
            subprocess.run(["pdftotext", "-layout", str(pdf), str(target)], check=False,
                           capture_output=True)
        if target.exists():
            texts[(pdf.parent.name, pdf.stem)] = target.read_text(errors="ignore")
    return texts
