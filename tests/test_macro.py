from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from bist_harness.data.macro import (
    MacroDataError,
    asof_value,
    assign_available_from,
    fetch_evds,
    fetch_fred,
    fetch_series,
    get_macro_context,
    load_csv_series,
    load_macro_observations,
)

SESSIONS = pd.bdate_range("2024-01-01", "2026-10-16")


def fake_http(payload=None, text=None, status=200):
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(status_code=status, json=lambda: payload, text=text)

    get.calls = calls
    return get


def test_fetch_evds_parses_daily_and_sends_key():
    http = fake_http({"items": [
        {"Tarih": "02-01-2025", "TP_DK_USD_A_YTL": "35.36"},
        {"Tarih": "03-01-2025", "TP_DK_USD_A_YTL": None},
    ]})
    s = fetch_evds("TP.DK.USD.A.YTL", date(2025, 1, 1), date(2025, 1, 5), api_key="k",
                   http_get=http)
    assert s.to_dict() == {pd.Timestamp("2025-01-02"): 35.36}
    assert http.calls[0][1]["headers"] == {"key": "k"}
    assert "startDate=01-01-2025" in http.calls[0][0]


def test_fetch_evds_parses_monthly_dates():
    http = fake_http({"items": [{"Tarih": "2025-3", "TP_FG_J0": "2500.5"}]})
    s = fetch_evds("TP.FG.J0", date(2025, 1, 1), date(2025, 6, 1), api_key="k", http_get=http)
    assert s.index[0] == pd.Timestamp("2025-03-01")


def test_fetch_evds_requires_key(monkeypatch):
    monkeypatch.delenv("EVDS_API_KEY", raising=False)
    with pytest.raises(MacroDataError, match="EVDS_API_KEY"):
        fetch_evds("X", date(2025, 1, 1), date(2025, 1, 2))


def test_fetch_evds_http_error():
    with pytest.raises(MacroDataError, match="403"):
        fetch_evds("X", date(2025, 1, 1), date(2025, 1, 2), api_key="k",
                   http_get=fake_http(status=403))


def test_fetch_fred_parses_csv():
    http = fake_http(text="observation_date,DFEDTARU\n2025-09-17,4.50\n2025-09-18,4.25\n")
    s = fetch_fred("DFEDTARU", http_get=http)
    assert s.loc["2025-09-18"] == 4.25


def test_evds_failure_uses_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("EVDS_API_KEY", raising=False)
    csv = tmp_path / "fx.csv"
    csv.write_text("d,v\n2025-01-02,35.0\n")
    spec = {"source": "evds", "code": "X",
            "fallback": {"source": "csv", "path": str(csv), "date_column": "d",
                         "value_column": "v"}}
    s = fetch_series("usd_try", spec, date(2025, 1, 1), date(2025, 1, 3))
    assert s.iloc[0] == 35.0


def test_same_session_rule_moves_weekend_to_monday():
    obs = pd.Series([4.25], index=pd.DatetimeIndex(["2025-09-20"]))  # Saturday
    out = assign_available_from(obs, "same_session", SESSIONS)
    assert out.loc[0, "available_from"] == pd.Timestamp("2025-09-22")


def test_cpi_monthly_day3_rule_and_asof():
    cpi = pd.Series([100.0, 103.0], index=pd.DatetimeIndex(["2025-02-01", "2025-03-01"]))
    frame = assign_available_from(cpi, "monthly_day3", SESSIONS)
    march = frame[frame.obs_date == "2025-03-01"].iloc[0]
    assert march["release_date"] == pd.Timestamp("2025-04-03")
    assert march["available_from"] == pd.Timestamp("2025-04-03")
    assert asof_value(frame, pd.Timestamp("2025-04-02"))["obs_date"] == pd.Timestamp("2025-02-01")
    assert asof_value(frame, pd.Timestamp("2025-04-03"))["obs_date"] == pd.Timestamp("2025-03-01")


def test_release_override_wins():
    cpi = pd.Series([1.0], index=pd.DatetimeIndex(["2025-12-01"]))
    frame = assign_available_from(cpi, "monthly_day3", SESSIONS,
                                  {pd.Timestamp("2025-12-01"): pd.Timestamp("2026-01-05")})
    assert frame.loc[0, "available_from"] == pd.Timestamp("2026-01-05")


def test_unknown_rule_rejected():
    with pytest.raises(MacroDataError):
        assign_available_from(pd.Series([1.0], index=pd.DatetimeIndex(["2025-01-01"])),
                              "whenever", SESSIONS)


def test_official_policy_rate_file():
    s = load_csv_series("data/manual/macro/tcmb_policy_rate.csv", "effective_date",
                        "policy_rate")
    frame = assign_available_from(s, "same_session", SESSIONS)
    assert asof_value(frame, pd.Timestamp("2025-04-17"))["value"] == 42.5
    assert asof_value(frame, pd.Timestamp("2025-04-18"))["value"] == 46.0
    assert s.index.is_monotonic_increasing


def _context_inputs():
    usd = pd.Series(30.0, index=SESSIONS[SESSIONS <= "2025-06-30"])
    usd.loc["2025-06-02":] = 33.0  # +10% move inside the last 20 sessions
    policy = pd.Series([50.0, 46.0], index=pd.DatetimeIndex(["2024-03-22", "2025-04-18"]))
    months = pd.date_range("2024-01-01", "2025-05-01", freq="MS")
    cpi = pd.Series([100 * 1.03**i for i in range(len(months))], index=months)
    fed = pd.Series(4.5, index=SESSIONS[SESSIONS <= "2025-03-31"])
    config = {"series": {
        "usd_try": {"release_rule": "same_session", "stale_after_days": 7},
        "policy_rate": {"release_rule": "same_session", "stale_after_days": None},
        "cpi_index": {"release_rule": "monthly_day3", "stale_after_days": 70},
        "fed_upper": {"release_rule": "same_session", "stale_after_days": 10},
        "eur_try": {"release_rule": "same_session", "stale_after_days": 7},
    }, "fx_stress_threshold_20d": 0.05}
    obs = {
        "usd_try": assign_available_from(usd, "same_session", SESSIONS),
        "policy_rate": assign_available_from(policy, "same_session", SESSIONS),
        "cpi_index": assign_available_from(cpi, "monthly_day3", SESSIONS),
        "fed_upper": assign_available_from(fed, "same_session", SESSIONS),
    }
    return obs, config


def test_macro_context_values_and_regime():
    obs, config = _context_inputs()
    ctx = get_macro_context("2025-06-20", obs, SESSIONS, config)
    v = ctx["values"]
    assert v["usd_try"] == 33.0
    assert v["usd_try_chg_20d"] == pytest.approx(0.10)
    assert v["policy_rate"] == 46.0 and v["policy_rate_chg_3m"] == pytest.approx(-4.0)
    assert v["cpi_yoy"] == pytest.approx((1.03**12 - 1) * 100)
    assert v["cpi_mom"] == pytest.approx(3.0)
    assert v["real_policy_rate"] == pytest.approx(46.0 - (1.03**12 - 1) * 100)
    assert ctx["observations"]["cpi_index"]["obs_date"] == "2025-05-01"
    assert ctx["regime"]["fx_stress"] and ctx["regime"]["policy_direction"] == "easing"


def test_macro_context_warnings():
    obs, config = _context_inputs()
    ctx = get_macro_context("2025-06-20", obs, SESSIONS, config)
    assert "MACRO_STALE:fed_upper" in ctx["warnings"]
    assert "MACRO_UNAVAILABLE:eur_try" in ctx["warnings"]


def test_macro_context_never_uses_unreleased_cpi():
    obs, config = _context_inputs()
    ctx = get_macro_context("2025-05-02", obs, SESSIONS, config)  # April CPI out on 3 May
    assert ctx["observations"]["cpi_index"]["obs_date"] == "2025-03-01"


def test_load_observations_respects_freeze(tmp_path):
    csv = tmp_path / "p.csv"
    csv.write_text("d,v\n2026-01-23,37\n2026-11-01,35\n")
    config = {"series": {"policy_rate": {
        "source": "csv", "path": str(csv), "date_column": "d", "value_column": "v",
        "release_rule": "same_session"}}}
    obs = load_macro_observations(SESSIONS, config, cache_dir=tmp_path / "c")
    assert obs["policy_rate"]["obs_date"].max() == pd.Timestamp("2026-01-23")
    cached = load_macro_observations(SESSIONS, config, cache_dir=tmp_path / "c")
    assert len(cached["policy_rate"]) == 1


@pytest.mark.network
def test_live_fred():
    assert fetch_fred("DFEDTARU").index.max() >= pd.Timestamp("2026-01-01")


def test_cpi_uses_rebased_series():
    from bist_harness.data.macro import load_macro_config

    assert load_macro_config()["series"]["cpi_index"]["code"] == "TP.TUKFIY2025.GENEL"


def test_fetch_evds_splits_long_ranges_into_chunks():
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        start = url.split("startDate=")[1][:10]
        return SimpleNamespace(status_code=200, json=lambda: {"items": [
            {"Tarih": start, "TP_DK_USD_A_YTL": "1.0"}]})

    s = fetch_evds("TP.DK.USD.A.YTL", date(2020, 1, 1), date(2022, 6, 30), api_key="k",
                   http_get=get)
    assert len(calls) == 3
    assert "startDate=01-01-2020&endDate=30-12-2020" in calls[0]
    assert "endDate=30-06-2022" in calls[-1]
    assert len(s) == 3 and s.index.is_monotonic_increasing
