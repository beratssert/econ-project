from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bist_harness.data.fundamental_metrics import (
    calculate_quarterly_changes,
    get_fundamental_metrics,
)
from bist_harness.data.fundamentals import align_financial_disclosure_dates, load_fundamentals

SAMPLE = Path(__file__).parent / "fixtures" / "fundamentals_sample.csv"
SESSIONS = pd.bdate_range("2025-01-02", "2025-12-31")


@pytest.fixture
def metrics():
    aligned = align_financial_disclosure_dates(load_fundamentals([SAMPLE]), SESSIONS)
    prices = {"TUPRS": pd.Series(10.0, index=SESSIONS), "AKBNK": pd.Series(5.0, index=SESSIONS)}
    return get_fundamental_metrics(aligned, prices)


def row(df, ticker, period):
    return df[(df.ticker == ticker) & (df.fiscal_period == period)].iloc[0]


def test_ytd_growth_uses_same_report_comparative(metrics):
    r = row(metrics, "TUPRS", "2024Q4")
    assert r.revenue_growth_ytd == pytest.approx(1000 / 900 - 1)
    assert r.ebitda_growth_ytd == pytest.approx(0.2)
    assert r.net_income_growth_ytd == pytest.approx(0.2)


def test_margins_and_margin_change(metrics):
    r = row(metrics, "TUPRS", "2025Q1")
    assert r.ebitda_margin == pytest.approx(30 / 260)
    assert r.ebitda_margin_prev == pytest.approx(28 / 240)
    assert r.ebitda_margin_change == pytest.approx(30 / 260 - 28 / 240)
    assert r.net_margin == pytest.approx(15 / 260)


def test_annualized_returns_and_leverage(metrics):
    r = row(metrics, "TUPRS", "2025Q1")  # Q1 -> x4
    assert r.roe == pytest.approx(15 * 4 / 820)
    assert r.roa == pytest.approx(15 * 4 / 2100)
    assert r.net_debt == pytest.approx(480 - 210)
    assert r.net_debt_to_ebitda == pytest.approx(270 / (30 * 4))
    assert r.debt_to_equity == pytest.approx(480 / 820)


def test_liquidity_and_cash_conversion(metrics):
    r = row(metrics, "TUPRS", "2024Q4")
    assert r.current_ratio == pytest.approx(900 / 600)
    assert r.quick_ratio == pytest.approx((900 - 300) / 600)
    assert r.ocf_conversion == pytest.approx(90 / 60)


def test_valuation_at_disclosure_price(metrics):
    r = row(metrics, "TUPRS", "2024Q4")  # annual: no annualization
    mcap = 10.0 * 192.7
    assert r.price_at_disclosure == 10.0
    assert r.market_cap == pytest.approx(mcap)
    assert r.pe == pytest.approx(mcap / 60)
    assert r.pb == pytest.approx(mcap / 800)
    assert r.ev_ebitda == pytest.approx((mcap + 300) / 120)


def test_bank_metrics_exclude_industrial_ratios(metrics):
    r = row(metrics, "AKBNK", "2025Q1")
    for col in ("ebitda_margin", "net_debt_to_ebitda", "current_ratio", "quick_ratio",
                "ev_ebitda", "debt_to_equity"):
        assert np.isnan(r[col]), col
    assert r.roe == pytest.approx(12 * 4 / 600)
    assert r.nii_growth_ytd == pytest.approx(40 / 35 - 1)
    assert r.loan_to_deposit == pytest.approx(3000 / 3500)
    assert r.pb == pytest.approx(5.0 * 5200 / 600)


def test_growth_undefined_for_non_positive_base():
    df = pd.DataFrame({
        "ticker": ["X"], "fiscal_period": ["2025Q4"], "is_bank": [False],
        "revenue_ytd": [100.0], "revenue_ytd_prev": [0.0], "ebitda_ytd": [10.0],
        "ebitda_ytd_prev": [5.0], "net_income_ytd": [5.0], "net_income_ytd_prev": [-2.0],
        "operating_cf_ytd": [1.0], "operating_cf_ytd_prev": [1.0],
        "net_interest_income_ytd": [np.nan], "net_interest_income_ytd_prev": [np.nan],
        "total_assets": [1.0], "total_equity": [1.0], "total_debt": [0.0], "cash": [0.0],
        "current_assets": [1.0], "current_liabilities": [1.0], "inventories": [0.0],
        "shares_outstanding": [1.0], "loans": [np.nan], "deposits": [np.nan],
        "available_from": [pd.Timestamp("2026-03-02")],
    })
    m = get_fundamental_metrics(df)
    assert np.isnan(m.loc[0, "revenue_growth_ytd"])
    assert np.isnan(m.loc[0, "net_income_growth_ytd"])
    assert bool(m.loc[0, "net_income_sign_change"])


def test_quarterly_changes(metrics):
    ch = calculate_quarterly_changes(metrics)
    tuprs = ch[ch.ticker == "TUPRS"].set_index("fiscal_period")
    # Q1 discrete = YTD; Q2 discrete = H1 - Q1
    assert tuprs.loc["2025Q1", "revenue_q"] == 260
    assert tuprs.loc["2025Q2", "revenue_q"] == pytest.approx(540 - 260)
    assert tuprs.loc["2025Q2", "revenue_qoq"] == pytest.approx(280 / 260 - 1)
    # Q4 -> Q1 crosses fiscal years: Q4 discrete value unknown without Q3
    assert np.isnan(tuprs.loc["2024Q4", "revenue_q"])
    assert tuprs.loc["2025Q1", "roe_chg"] == pytest.approx(15 * 4 / 820 - 60 / 800)
    assert tuprs["qoq_mixed_units"].all()


def test_quarterly_changes_use_latest_restatement(metrics):
    restated = metrics[metrics.fiscal_period == "2025Q1"].copy()
    restated["disclosure_ts"] = restated["disclosure_ts"] + pd.Timedelta(days=30)
    restated["revenue_ytd"] = 300
    ch = calculate_quarterly_changes(pd.concat([metrics, restated]))
    tuprs = ch[ch.ticker == "TUPRS"].set_index("fiscal_period")
    assert tuprs.loc["2025Q1", "revenue_q"] == 300
