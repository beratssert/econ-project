"""Audit data/manual/fundamentals against consistency rules and the KAP PDFs in data/kap_raw.

    python scripts/audit_fundamentals.py      # writes reports/fundamentals_audit.md
"""

from __future__ import annotations

from bist_harness.data.fundamental_audit import (
    comparative_ratios,
    consistency_checks,
    detect_reporting_basis,
    extract_pdf_texts,
    pdf_crosscheck,
    ratio_outliers,
)
from bist_harness.data.fundamentals import load_fundamentals
from bist_harness.settings import DATA_DIR, PROJECT_ROOT
from bist_harness.universe import reporting_basis

TEAM = "Hanifi Berat Sert — 20230808617 · Halit Dündar — 20230808620"

MANUAL_NOTES = [
    "TOASO 2025Q2: revenue was entered as 130,813.5 / 105,244.6; the KAP report shows "
    "Hasilat 95,098.3 + finance-sector revenue 5,180.2 = 100,278.4 (prior 86,601.9). Corrected "
    "in commit 0fcf73a. EBITDA (-665.950 + 3,537.256) and the other fields matched.",
    "TOASO 2025Q2 operating_cf_ytd_prev = 0.701 is correct (701 thousand TRY in the report); "
    "the text matcher ignores three-digit numbers.",
    "CCOLA 2024Q4 revenue_ytd_prev (145,884): the comparative column uses an unmapped PDF font "
    "and cannot be text-matched; the 2025Q4 report's restated 2024 figure (180,216) divided by "
    "the 2024 actual (137,683) gives 1.309, the common TMS 29 factor, so the series is "
    "consistent.",
    "TOASO 2026 reports restate the 2025 comparatives beyond the CPI factor (revenue x1.05, "
    "EBITDA x1.4-2.0, net income x1.9 vs the 2025 reports), most likely because of the 2025 "
    "Stellantis Turkiye business combination. Values match the PDFs; growth for TOASO is "
    "therefore taken from same-report comparatives only (as designed) and flagged in Scenario 4.",
    "EREGL and THYAO (USD functional currency), PGSUS (EUR) and AKBNK (BDDK bank) do not apply "
    "TMS 29: their comparatives are nominal, so YTD growth mixes real growth with inflation/FX "
    "translation. Scenario 4 reports them separately.",
]


def main() -> None:
    df = load_fundamentals()
    issues = consistency_checks(df)
    ratios = comparative_ratios(df)
    basis = detect_reporting_basis(ratios)
    basis["configured_basis"] = basis["ticker"].map(reporting_basis())
    basis["agrees"] = (basis["detected_basis"] == "tms29") == (
        basis["configured_basis"] == "tms29")
    texts = extract_pdf_texts(DATA_DIR / "kap_raw", DATA_DIR / "cache" / "kap_text")
    cross = pdf_crosscheck(df, texts)
    found = cross.dropna(subset=["found"])
    by_ticker = found.groupby("ticker")["found"].agg(["mean", "size"]).reset_index()
    lines = [
        "# Fundamentals data audit", "", f"Team: {TEAM}", "",
        f"{len(df)} rows, {df['ticker'].nunique()} tickers. Units: TRY millions.", "",
        "## Consistency checks", "",
        issues.to_markdown(index=False) if len(issues) else "_No issues._", "",
        "## Reporting basis (comparative-column ratio)", "",
        basis.round(3).to_markdown(index=False), "",
        "## Comparative-ratio outliers (>5% from the ticker median)", "",
        ratio_outliers(ratios).round(3).to_markdown(index=False) or "_none_", "",
        "## Cross-check against KAP PDFs (reported, non-derived fields)", "",
        f"Matched {int(found['found'].sum())} of {len(found)} values.", "",
        by_ticker.round(3).to_markdown(index=False), "",
        "Unmatched values:", "",
        found[~found["found"]].to_markdown(index=False) or "_none_", "",
        "EBITDA (operating profit + depreciation & amortization) and total_debt (borrowings + "
        "lease liabilities) are derived and checked by hand, not by text matching.", "",
        "## Manual review notes", "", *[f"- {n}" for n in MANUAL_NOTES],
    ]
    out = PROJECT_ROOT / "reports" / "fundamentals_audit.md"
    out.write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
