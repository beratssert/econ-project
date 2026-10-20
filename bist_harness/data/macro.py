"""Macro context layer: FX, TCMB policy rate, Fed target range and TUIK CPI.

Each observation gets an `available_from` session according to its publication rule, and
analyses at date t only see observations with available_from <= t. Revised or future values
are never back-filled into earlier decisions.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv

from bist_harness.settings import (
    CONFIG_DIR,
    DATA_DIR,
    DATA_FREEZE_DATE,
    PRICE_START,
    PROJECT_ROOT,
)

MACRO_CONFIG = CONFIG_DIR / "macro.yaml"
CACHE_DIR = DATA_DIR / "cache" / "macro"
EVDS_BASE_URL = os.getenv("EVDS_BASE_URL", "https://evds3.tcmb.gov.tr/igmevdsms-dis/")
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
EVDS_CHUNK_DAYS = 365

HttpGet = Callable[..., requests.Response]


class MacroDataError(RuntimeError):
    pass


def load_macro_config(path: Path = MACRO_CONFIG) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ----------------------------------------------------------------------------- fetchers
def _parse_evds_date(value: str) -> pd.Timestamp:
    value = str(value)
    if len(value.split("-")) == 3:
        return pd.to_datetime(value, format="%d-%m-%Y")
    year, month = value.split("-")  # monthly series: 'YYYY-M'
    return pd.Timestamp(int(year), int(month), 1)


def fetch_evds(
    code: str,
    start: date,
    end: date,
    api_key: str | None = None,
    http_get: HttpGet = requests.get,
    base_url: str = EVDS_BASE_URL,
    chunk_days: int = EVDS_CHUNK_DAYS,
) -> pd.Series:
    """Fetch one EVDS series. Requests are split into chunks because the EVDS3 endpoint
    silently truncates long daily ranges to the most recent observations."""
    key = api_key or os.getenv("EVDS_API_KEY")
    if not key:
        raise MacroDataError("EVDS_API_KEY is not set")
    column = code.replace(".", "_")
    rows: dict[pd.Timestamp, float] = {}
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(end, chunk_start + timedelta(days=chunk_days - 1))
        url = (f"{base_url}series={code}&startDate={chunk_start:%d-%m-%Y}"
               f"&endDate={chunk_end:%d-%m-%Y}&type=json")
        resp = http_get(url, headers={"key": key}, timeout=30)
        if resp.status_code != 200:
            raise MacroDataError(f"EVDS {code}: HTTP {resp.status_code}")
        for item in resp.json().get("items", []):
            if item.get(column) not in (None, "", "null"):
                rows[_parse_evds_date(item["Tarih"])] = float(item[column])
        chunk_start = chunk_end + timedelta(days=1)
    return pd.Series(rows, name=code, dtype=float).sort_index()


def fetch_fred(code: str, http_get: HttpGet = requests.get) -> pd.Series:
    resp = http_get(FRED_CSV_URL.format(code=code), timeout=30)
    if resp.status_code != 200:
        raise MacroDataError(f"FRED {code}: HTTP {resp.status_code}")
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna()
    return pd.Series(df["value"].values, index=pd.to_datetime(df["date"]), name=code)


def fetch_yahoo_close(symbol: str, start: date, end: date) -> pd.Series:
    from bist_harness.data.market import get_stock_history

    return get_stock_history(symbol, start, end)["close"].rename(symbol)


def load_csv_series(path: str | Path, date_column: str, value_column: str) -> pd.Series:
    df = pd.read_csv(PROJECT_ROOT / path if not Path(path).is_absolute() else path)
    return pd.Series(
        pd.to_numeric(df[value_column]).values,
        index=pd.to_datetime(df[date_column]),
        name=value_column,
    ).sort_index()


# ----------------------------------------------------------------------- availability
def assign_available_from(
    obs: pd.Series,
    rule: str,
    sessions: pd.DatetimeIndex,
    overrides: dict[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Return DataFrame(obs_date, value, release_date, available_from)."""
    sessions = pd.DatetimeIndex(sessions).sort_values()
    obs = obs.dropna().sort_index()
    if rule == "same_session":
        release = pd.DatetimeIndex(obs.index)
    elif rule == "monthly_day3":
        release = pd.DatetimeIndex(
            [(d + pd.offsets.MonthBegin(1)).replace(day=3) for d in obs.index]
        )
    else:
        raise MacroDataError(f"unknown release rule {rule}")
    if overrides:
        release = pd.DatetimeIndex(
            [overrides.get(d, r) for d, r in zip(obs.index, release, strict=True)]
        )
    pos = sessions.searchsorted(release.normalize(), side="left")
    available = [sessions[p] if p < len(sessions) else pd.NaT for p in pos]
    return pd.DataFrame(
        {
            "obs_date": obs.index,
            "value": obs.values,
            "release_date": release,
            "available_from": pd.DatetimeIndex(available),
        }
    )


def load_release_overrides(
    path: Path = DATA_DIR / "manual" / "macro" / "release_overrides.csv",
) -> dict[str, dict[pd.Timestamp, pd.Timestamp]]:
    if not Path(path).exists():
        return {}
    df = pd.read_csv(path, parse_dates=["obs_date", "release_date"])
    return {
        name: dict(zip(grp["obs_date"], grp["release_date"], strict=True))
        for name, grp in df.groupby("series")
    }


def fetch_series(name: str, spec: dict, start: date, end: date, **fetch_kwargs) -> pd.Series:
    source = spec["source"]
    if source == "evds":
        try:
            return fetch_evds(spec["code"], start, end, **fetch_kwargs.get("evds", {}))
        except MacroDataError:
            fb = spec.get("fallback")
            if not fb:
                raise
            return fetch_series(name, fb, start, end, **fetch_kwargs)
    if source == "fred":
        return fetch_fred(spec["code"], **fetch_kwargs.get("fred", {}))
    if source == "yahoo":
        return fetch_yahoo_close(spec["code"], start, end)
    if source == "csv":
        return load_csv_series(spec["path"], spec["date_column"], spec["value_column"])
    raise MacroDataError(f"{name}: unknown source {source}")


def load_macro_observations(
    sessions: pd.DatetimeIndex,
    config: dict | None = None,
    start: date = PRICE_START,
    freeze: date = DATA_FREEZE_DATE,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
    **fetch_kwargs,
) -> dict[str, pd.DataFrame]:
    """Fetch every configured series and attach availability; frozen at `freeze`."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    config = config or load_macro_config()
    overrides = load_release_overrides()
    out: dict[str, pd.DataFrame] = {}
    for name, spec in config["series"].items():
        path = Path(cache_dir) / f"{name}_{freeze.isoformat()}.parquet"
        if use_cache and path.exists():
            frame = pd.read_parquet(path)
        else:
            raw = fetch_series(name, spec, start, freeze, **fetch_kwargs)
            raw = raw[raw.index <= pd.Timestamp(freeze)]
            frame = assign_available_from(raw, spec["release_rule"], sessions,
                                          overrides.get(name))
            frame = frame[frame["available_from"] <= pd.Timestamp(freeze)]
            if use_cache:
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(path)
                path.with_suffix(".meta.json").write_text(json.dumps({
                    "series": name, "source": spec["source"], "code": spec.get("code"),
                    "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "freeze_date": freeze.isoformat(), "rows": len(frame),
                }, indent=2))
        out[name] = frame
    return out


def asof_value(frame: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series | None:
    known = frame[frame["available_from"] <= as_of]
    if known.empty:
        return None
    return known.sort_values(["available_from", "obs_date"]).iloc[-1]


def _value_n_sessions_ago(
    frame: pd.DataFrame, as_of: pd.Timestamp, sessions: pd.DatetimeIndex, n: int
) -> float | None:
    pos = sessions.searchsorted(as_of, side="right") - 1 - n
    if pos < 0:
        return None
    row = asof_value(frame, sessions[pos])
    return None if row is None else float(row["value"])


def _cpi_change(frame: pd.DataFrame, as_of: pd.Timestamp, months: int) -> float | None:
    known = frame[frame["available_from"] <= as_of].set_index("obs_date")["value"]
    if known.empty:
        return None
    latest = known.index.max()
    base = latest - pd.DateOffset(months=months)
    if base not in known.index:
        return None
    return float(known.loc[latest] / known.loc[base] - 1)


def get_macro_context(
    as_of: date | pd.Timestamp,
    observations: dict[str, pd.DataFrame],
    sessions: pd.DatetimeIndex,
    config: dict | None = None,
) -> dict:
    """Point-in-time macro snapshot with publication metadata and warnings."""
    config = config or load_macro_config()
    t = pd.Timestamp(as_of)
    ctx: dict = {"as_of": t.date().isoformat(), "values": {}, "observations": {},
                 "warnings": []}
    for name, spec in config["series"].items():
        frame = observations.get(name)
        row = None if frame is None else asof_value(frame, t)
        if row is None:
            ctx["warnings"].append(f"MACRO_UNAVAILABLE:{name}")
            continue
        ctx["values"][name] = float(row["value"])
        ctx["observations"][name] = {
            "obs_date": row["obs_date"].date().isoformat(),
            "available_from": row["available_from"].date().isoformat(),
        }
        stale = spec.get("stale_after_days")
        if stale and (t - row["obs_date"]).days > stale:
            ctx["warnings"].append(f"MACRO_STALE:{name}")

    v = ctx["values"]
    for fx in ("usd_try", "eur_try"):
        if fx in observations and fx in v:
            past = _value_n_sessions_ago(observations[fx], t, sessions, 20)
            v[f"{fx}_chg_20d"] = None if past is None else v[fx] / past - 1
    if "policy_rate" in observations and "policy_rate" in v:
        past = _value_n_sessions_ago(observations["policy_rate"], t, sessions, 63)
        v["policy_rate_chg_3m"] = None if past is None else v["policy_rate"] - past
    if "cpi_index" in observations:
        yoy = _cpi_change(observations["cpi_index"], t, 12)
        mom = _cpi_change(observations["cpi_index"], t, 1)
        v["cpi_yoy"] = None if yoy is None else yoy * 100
        v["cpi_mom"] = None if mom is None else mom * 100
        if v.get("cpi_yoy") is not None and "policy_rate" in v:
            v["real_policy_rate"] = v["policy_rate"] - v["cpi_yoy"]

    threshold = config.get("fx_stress_threshold_20d", 0.05)
    chg = v.get("usd_try_chg_20d")
    regime = {
        "fx_stress": bool(chg is not None and chg > threshold),
        "policy_direction": (
            None if v.get("policy_rate_chg_3m") is None
            else "tightening" if v["policy_rate_chg_3m"] > 0
            else "easing" if v["policy_rate_chg_3m"] < 0 else "on_hold"
        ),
    }
    regime["hard_risk"] = regime["fx_stress"]
    ctx["regime"] = regime
    return ctx
