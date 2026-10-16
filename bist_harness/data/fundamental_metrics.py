"""Fundamental ratios and period-to-period changes.

Primary growth measure: YTD vs the prior-year YTD comparative from the same report (same
purchasing power under TMS 29). Discrete quarterly values come from differencing consecutive
YTD reports of one fiscal year; because those reports are restated to different measuring
units, QoQ figures are secondary and flagged.

Banks use a separate set: EBITDA, liquidity ratios and Net Debt/EBITDA are not meaningful for
BDDK-format statements and are left empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANNUALIZE_NOTE = "flow metrics annualized as YTD * 4 / quarter"


def _div(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return out.where(b.notna() & (b != 0))


def _growth(cur, prev):
    """Growth only defined for a positive base; otherwise NaN (sign changes are flagged)."""
    prev = pd.to_numeric(prev, errors="coerce")
    return (_div(cur, prev) - 1).where(prev > 0)


def quarter_number(fiscal_period: pd.Series) -> pd.Series:
    return fiscal_period.astype(str).str[-1].astype(int)


def valuation_ratios(rows: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """P/E, P/B, EV/EBITDA from close prices (TRY) and annualized report values (TRY mn)."""
    market_cap = price * rows["shares_outstanding"]
    ev = market_cap + (rows["total_debt"] - rows["cash"])
    return pd.DataFrame(
        {
            "market_cap": market_cap,
            "pe": _div(market_cap, rows["net_income_ann"]).where(rows["net_income_ann"] > 0),
            "pb": _div(market_cap, rows["total_equity"]),
            "ev_ebitda": _div(ev, rows["ebitda_ann"]).where(rows["ebitda_ann"] > 0),
        },
        index=rows.index,
    )


def get_fundamental_metrics(
    aligned: pd.DataFrame, close_prices: dict[str, pd.Series] | None = None
) -> pd.DataFrame:
    """Ratios for each report row.

    `close_prices` maps ticker -> raw (unadjusted) daily close; valuation uses the close of
    `available_from`, the first session at which the report was public.
    """
    df = aligned.copy()
    q = quarter_number(df["fiscal_period"])
    ann = 4 / q
    df["net_income_ann"] = df["net_income_ytd"] * ann
    df["ebitda_ann"] = (df["ebitda_ytd"] * ann).where(~df["is_bank"])

    df["revenue_growth_ytd"] = _growth(df["revenue_ytd"], df["revenue_ytd_prev"])
    df["ebitda_growth_ytd"] = _growth(df["ebitda_ytd"], df["ebitda_ytd_prev"])
    df["net_income_growth_ytd"] = _growth(df["net_income_ytd"], df["net_income_ytd_prev"])
    df["nii_growth_ytd"] = _growth(df["net_interest_income_ytd"],
                                   df["net_interest_income_ytd_prev"])
    df["net_income_sign_change"] = np.sign(df["net_income_ytd"]) != np.sign(
        df["net_income_ytd_prev"]
    )

    df["ebitda_margin"] = _div(df["ebitda_ytd"], df["revenue_ytd"])
    df["ebitda_margin_prev"] = _div(df["ebitda_ytd_prev"], df["revenue_ytd_prev"])
    df["ebitda_margin_change"] = df["ebitda_margin"] - df["ebitda_margin_prev"]
    df["net_margin"] = _div(df["net_income_ytd"], df["revenue_ytd"])
    df["net_margin_prev"] = _div(df["net_income_ytd_prev"], df["revenue_ytd_prev"])
    df["net_margin_change"] = df["net_margin"] - df["net_margin_prev"]

    df["roe"] = _div(df["net_income_ann"], df["total_equity"])
    df["roa"] = _div(df["net_income_ann"], df["total_assets"])
    df["net_debt"] = (df["total_debt"] - df["cash"]).where(~df["is_bank"])
    df["net_debt_to_ebitda"] = _div(df["net_debt"], df["ebitda_ann"])
    df["debt_to_equity"] = _div(df["total_debt"], df["total_equity"]).where(~df["is_bank"])
    df["current_ratio"] = _div(df["current_assets"], df["current_liabilities"]).where(
        ~df["is_bank"]
    )
    df["quick_ratio"] = _div(
        df["current_assets"] - df["inventories"].fillna(0), df["current_liabilities"]
    ).where(~df["is_bank"])
    df["ocf_conversion"] = _div(df["operating_cf_ytd"], df["net_income_ytd"]).where(
        df["net_income_ytd"] > 0
    )
    df["ocf_conversion_prev"] = _div(df["operating_cf_ytd_prev"],
                                     df["net_income_ytd_prev"]).where(
        df["net_income_ytd_prev"] > 0
    )
    df["loan_to_deposit"] = _div(df["loans"], df["deposits"]).where(df["is_bank"])
    df["equity_to_assets"] = _div(df["total_equity"], df["total_assets"])

    for col in ("ebitda_margin", "ebitda_margin_prev", "ebitda_margin_change",
                "ebitda_growth_ytd", "net_margin", "net_margin_prev", "net_margin_change",
                "revenue_growth_ytd"):
        df[col] = df[col].where(~df["is_bank"])

    df["price_at_disclosure"] = np.nan
    if close_prices:
        for i, row in df.iterrows():
            series = close_prices.get(row["ticker"])
            day = row.get("available_from")
            if series is not None and pd.notna(day) and day in series.index:
                df.at[i, "price_at_disclosure"] = float(series.loc[day])
    vals = valuation_ratios(df, df["price_at_disclosure"])
    for col in vals.columns:
        df[col] = vals[col]
    df.loc[df["is_bank"], "ev_ebitda"] = np.nan
    df.attrs["notes"] = ANNUALIZE_NOTE
    return df


CHANGE_COLUMNS = [
    "roe", "roa", "ebitda_margin", "net_margin", "net_debt_to_ebitda", "debt_to_equity",
    "current_ratio", "quick_ratio", "ocf_conversion", "pe", "pb", "ev_ebitda",
]


def calculate_quarterly_changes(metrics: pd.DataFrame) -> pd.DataFrame:
    """Changes between consecutive reports of each ticker.

    - `<ratio>_chg`: ratio minus the previous report's ratio.
    - `<flow>_q`: discrete quarter value (YTD differencing inside a fiscal year; Q1 = YTD).
    - `<flow>_qoq`: growth of the discrete quarter vs the previous quarter, flagged by
      `qoq_mixed_units` because consecutive reports use different TMS 29 measuring units.
    YoY changes are already in `*_growth_ytd` (same-report comparatives).
    """
    df = metrics.sort_values(["ticker", "period_end", "disclosure_ts"]).copy()
    # keep only the latest version of each period for change calculations
    df = df.groupby(["ticker", "fiscal_period"]).tail(1)
    df["fiscal_year"] = df["fiscal_period"].str[:4].astype(int)
    df["quarter"] = quarter_number(df["fiscal_period"])
    out = []
    for _, grp in df.groupby("ticker"):
        grp = grp.sort_values("period_end").copy()
        for col in CHANGE_COLUMNS:
            grp[f"{col}_chg"] = grp[col] - grp[col].shift(1)
        same_year_prev = (grp["fiscal_year"] == grp["fiscal_year"].shift(1)) & (
            grp["quarter"] == grp["quarter"].shift(1) + 1
        )
        for flow in ("revenue", "ebitda", "net_income", "operating_cf"):
            ytd = grp[f"{flow}_ytd"]
            q_val = np.where(grp["quarter"] == 1, ytd,
                             np.where(same_year_prev, ytd - ytd.shift(1), np.nan))
            grp[f"{flow}_q"] = q_val
            prev_q = grp[f"{flow}_q"].shift(1)
            consecutive = (grp["period_end"] - grp["period_end"].shift(1)).dt.days.between(80, 100)
            grp[f"{flow}_qoq"] = _growth(grp[f"{flow}_q"], prev_q).where(consecutive)
        grp["qoq_mixed_units"] = True
        out.append(grp)
    return pd.concat(out, ignore_index=True) if out else df
