from pathlib import Path

import pandas as pd

from bist_harness.data.fundamental_audit import (
    _number_keys,
    comparative_ratios,
    consistency_checks,
    detect_reporting_basis,
    pdf_crosscheck,
    ratio_outliers,
    value_in_text,
)
from bist_harness.data.fundamentals import load_fundamentals
from bist_harness.universe import reporting_basis

SAMPLE = Path(__file__).parent / "fixtures" / "fundamentals_sample.csv"


def panel(prev_factor=1.31, rows=None):
    base = pd.DataFrame({
        "ticker": "X", "fiscal_period": ["2025Q1", "2025Q2", "2026Q1", "2026Q2"],
        "period_end": pd.to_datetime(["2025-03-31", "2025-06-30", "2026-03-31", "2026-06-30"]),
        "disclosure_ts": pd.to_datetime(["2025-05-01", "2025-08-01", "2026-05-01",
                                         "2026-08-01"]),
        "is_bank": False, "revenue_ytd": [100.0, 210, 140, 300],
        "revenue_ytd_prev": [80.0, 170, 100 * prev_factor, 210 * prev_factor],
        "ebitda_ytd": 10.0, "ebitda_ytd_prev": [8.0, 8.0, 10 * prev_factor, 10 * prev_factor],
        "net_income_ytd": 5.0,
        "net_income_ytd_prev": [4.0, 4.0, 5 * prev_factor, 5 * prev_factor],
        "net_interest_income_ytd": float("nan"),
        "net_interest_income_ytd_prev": float("nan"), "total_assets": 500.0,
        "total_equity": 200.0, "current_assets": 300.0, "inventories": 50.0,
    })
    return base


def test_consistency_checks_flag_problems():
    df = panel()
    assert consistency_checks(df).empty
    bad = df.copy()
    bad.loc[1, "revenue_ytd"] = 90  # Q2 YTD below Q1
    bad.loc[0, "disclosure_ts"] = pd.Timestamp("2025-07-15")
    bad.loc[2, "current_assets"] = 900
    codes = set(consistency_checks(bad)["code"])
    assert {"YTD_NOT_INCREASING", "LATE_DISCLOSURE", "CURRENT_ASSETS_ABOVE_TOTAL"} <= codes


def test_reporting_basis_detection():
    tms = detect_reporting_basis(comparative_ratios(panel(1.31))).iloc[0]
    assert tms["detected_basis"] == "tms29" and abs(tms["median_ratio"] - 1.31) < 1e-9
    nominal = detect_reporting_basis(comparative_ratios(panel(1.0))).iloc[0]
    assert nominal["detected_basis"] == "nominal"


def test_ratio_outliers_catch_entry_error():
    df = panel(1.31)
    df.loc[3, "revenue_ytd_prev"] = 210 * 0.8  # wrong comparative
    out = ratio_outliers(comparative_ratios(df))
    assert ("X", "2026Q2", "revenue") in set(zip(out.ticker, out.period, out.metric,
                                                  strict=True))


def test_value_in_text_units():
    keys = _number_keys("Hasılat 95.098.254 ve 1.234,5 ile 812.345.678.901")
    assert value_in_text(95098.254, keys)        # thousand TRY
    assert value_in_text(812345.678901, keys)    # exact TRY
    assert not value_in_text(130813.523, keys)


def test_pdf_crosscheck_reports_missing_text():
    df = load_fundamentals([SAMPLE])
    texts = {("TUPRS", "2024Q4"): "1.000.000 900.000 60.000 50.000 2.000.000 800.000"}
    out = pdf_crosscheck(df, texts)
    tuprs = out[(out.ticker == "TUPRS") & (out.period == "2024Q4")].set_index("field")
    assert tuprs.loc["revenue_ytd", "found"] and tuprs.loc["total_assets", "found"]
    assert "<no pdf text>" in set(out["field"])


def test_configured_reporting_basis():
    basis = reporting_basis()
    assert basis["THYAO"] == "nominal_usd_functional" and basis["TUPRS"] == "tms29"
    assert len(basis) == 14
