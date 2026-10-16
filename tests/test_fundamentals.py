from pathlib import Path

import pandas as pd
import pytest

from bist_harness.data.fundamentals import (
    ALL_COLUMNS,
    FundamentalDataError,
    align_financial_disclosure_dates,
    asof_fundamentals,
    load_fundamentals,
    point_in_time_panel,
    write_template,
)

SAMPLE = Path(__file__).parent / "fixtures" / "fundamentals_sample.csv"
SESSIONS = pd.bdate_range("2025-01-02", "2025-12-31")


@pytest.fixture
def aligned():
    return align_financial_disclosure_dates(load_fundamentals([SAMPLE]), SESSIONS)


def test_template_has_all_columns(tmp_path):
    path = write_template(tmp_path / "T.csv")
    assert list(pd.read_csv(path).columns) == ALL_COLUMNS


def test_load_parses_types():
    df = load_fundamentals([SAMPLE])
    assert len(df) == 4
    assert df["is_bank"].dtype == bool
    assert df.loc[df.ticker == "AKBNK", "is_bank"].all()
    assert pd.api.types.is_datetime64_any_dtype(df["disclosure_ts"])


def test_after_close_disclosure_available_next_session(aligned):
    row = aligned[(aligned.ticker == "TUPRS") & (aligned.fiscal_period == "2024Q4")].iloc[0]
    assert row["available_from"] == pd.Timestamp("2025-03-04")  # 18:45 Monday -> Tuesday


def test_intraday_disclosure_available_same_session(aligned):
    row = aligned[(aligned.ticker == "TUPRS") & (aligned.fiscal_period == "2025Q1")].iloc[0]
    assert row["available_from"] == pd.Timestamp("2025-05-08")


def test_weekend_disclosure_available_next_monday(aligned):
    row = aligned[(aligned.ticker == "TUPRS") & (aligned.fiscal_period == "2025Q2")].iloc[0]
    assert row["available_from"] == pd.Timestamp("2025-08-11")


def test_asof_never_returns_future_reports(aligned):
    # Day before availability: the Q1 report must not be visible yet.
    before = asof_fundamentals(aligned, "2025-05-07", "TUPRS")
    assert before["fiscal_period"].tolist() == ["2024Q4"]
    on = asof_fundamentals(aligned, "2025-05-08", "TUPRS")
    assert on["fiscal_period"].tolist() == ["2025Q1"]
    assert asof_fundamentals(aligned, "2025-03-03", "TUPRS").empty


@pytest.mark.parametrize("as_of", pd.bdate_range("2025-01-02", "2025-12-31", freq="7D"))
def test_asof_leakage_property(aligned, as_of):
    out = asof_fundamentals(aligned, as_of)
    assert (out["available_from"] <= as_of).all()
    assert (out["disclosure_ts"].dt.normalize() <= as_of).all()


def test_point_in_time_panel_matches_asof(aligned):
    dates = pd.bdate_range("2025-03-01", "2025-08-31")
    panel = point_in_time_panel(aligned, dates)
    assert (panel["available_from"] <= panel["date"]).all()
    for day in dates[::15]:
        expected = asof_fundamentals(aligned, day).set_index("ticker")["fiscal_period"]
        got = panel[panel.date == day].set_index("ticker")["fiscal_period"]
        assert got.sort_index().to_dict() == expected.sort_index().to_dict()


def test_restatement_supersedes_after_its_disclosure(tmp_path):
    df = pd.read_csv(SAMPLE)
    restated = df.iloc[[1]].copy()
    restated["disclosure_ts"] = "2025-06-02 11:00"
    restated["net_income_ytd"] = 99
    path = tmp_path / "r.csv"
    pd.concat([df, restated]).to_csv(path, index=False)
    aligned = align_financial_disclosure_dates(load_fundamentals([path]), SESSIONS)
    assert asof_fundamentals(aligned, "2025-05-30", "TUPRS")["net_income_ytd"].item() == 15
    assert asof_fundamentals(aligned, "2025-06-02", "TUPRS")["net_income_ytd"].item() == 99


def test_disclosure_before_period_end_rejected(tmp_path):
    df = pd.read_csv(SAMPLE)
    df.loc[0, "disclosure_ts"] = "2024-12-15 10:00"
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(FundamentalDataError, match="not after period end"):
        load_fundamentals([path])


def test_missing_required_value_rejected(tmp_path):
    df = pd.read_csv(SAMPLE)
    df.loc[0, "revenue_ytd"] = None
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(FundamentalDataError, match="revenue_ytd"):
        load_fundamentals([path])


def test_bad_fiscal_period_rejected(tmp_path):
    df = pd.read_csv(SAMPLE)
    df.loc[0, "fiscal_period"] = "2024-Q4"
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(FundamentalDataError, match="fiscal_period"):
        load_fundamentals([path])


def test_pre_tms29_periods_excluded(tmp_path):
    df = pd.read_csv(SAMPLE)
    old = df.iloc[[0]].copy()
    old["fiscal_period"], old["period_end"], old["disclosure_ts"] = (
        "2023Q4", "2023-12-31", "2024-03-01 18:30")
    path = tmp_path / "o.csv"
    pd.concat([df, old]).to_csv(path, index=False)
    assert "2023Q4" not in load_fundamentals([path])["fiscal_period"].tolist()


def test_empty_directory_returns_empty(tmp_path):
    assert load_fundamentals(directory=tmp_path).empty
