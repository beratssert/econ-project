"""Market data layer: OHLCV for stocks and indices, frozen at DATA_FREEZE_DATE.

Source: Yahoo Finance via yfinance (educational use, subject to source availability/terms).
Prices are stored unadjusted together with Yahoo's adjusted close; `adj_factor` lets callers
derive adjusted OHLC consistently. Every cached file carries metadata (source, fetch time,
freeze date, row count, content hash) so analyses can record exact data versions.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from bist_harness.settings import DATA_DIR, DATA_FREEZE_DATE, PRICE_START

CACHE_DIR = DATA_DIR / "cache" / "market"
COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
INDEX_SYMBOLS = {"XU100": "XU100.IS", "XU030": "XU030.IS"}

Fetcher = Callable[[str, date, date], pd.DataFrame]


class MarketDataError(RuntimeError):
    pass


def yahoo_symbol(ticker: str) -> str:
    if "." in ticker or "=" in ticker or ticker.startswith("^"):
        return ticker
    return f"{ticker}.IS"


def yfinance_fetcher(symbol: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    # yfinance treats `end` as exclusive.
    return yf.download(
        symbol,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        actions=False,
        progress=False,
        multi_level_index=False,
        threads=False,
    )


def normalize_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Map provider columns to lower-case schema, tz-naive DatetimeIndex named 'date'."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise MarketDataError(f"missing columns {missing}")
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    df = df[COLUMNS].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def content_hash(df: pd.DataFrame) -> str:
    return format(int(pd.util.hash_pandas_object(df, index=True).sum()) & (2**64 - 1), "016x")


def _apply_freeze(df: pd.DataFrame, freeze: date) -> pd.DataFrame:
    return df.loc[df.index <= pd.Timestamp(freeze)]


def _cache_paths(symbol: str, start: date, freeze: date, cache_dir: Path) -> tuple[Path, Path]:
    stem = f"{symbol.replace('^', '_')}_{start.isoformat()}_{freeze.isoformat()}"
    return cache_dir / f"{stem}.parquet", cache_dir / f"{stem}.meta.json"


def _load_history(
    symbol: str,
    fetch_start: date,
    start: date,
    end: date,
    freeze: date,
    fetcher: Fetcher,
    cache_dir: Path,
    use_cache: bool,
) -> pd.DataFrame:
    if end > freeze:
        end = freeze
    data_path, meta_path = _cache_paths(symbol, fetch_start, freeze, cache_dir)
    if use_cache and data_path.exists() and meta_path.exists():
        df = pd.read_parquet(data_path)
        meta = json.loads(meta_path.read_text())
    else:
        df = _apply_freeze(normalize_ohlcv(fetcher(symbol, fetch_start, freeze)), freeze)
        if df.empty:
            raise MarketDataError(f"no data returned for {symbol}")
        meta = {
            "symbol": symbol,
            "source": "Yahoo Finance (yfinance)",
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "start": fetch_start.isoformat(),
            "freeze_date": freeze.isoformat(),
            "auto_adjust": False,
            "rows": len(df),
            "first_date": df.index.min().date().isoformat(),
            "last_date": df.index.max().date().isoformat(),
            "version": content_hash(df),
        }
        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(data_path)
            meta_path.write_text(json.dumps(meta, indent=2))
    if df.index.max() > pd.Timestamp(freeze):
        raise MarketDataError(f"{symbol}: data after freeze date {freeze}")
    out = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))].copy()
    out.attrs["metadata"] = meta
    return out


def get_stock_history(
    ticker: str,
    start: date = PRICE_START,
    end: date = DATA_FREEZE_DATE,
    *,
    freeze: date = DATA_FREEZE_DATE,
    fetcher: Fetcher = yfinance_fetcher,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """OHLCV + adjusted close for a BIST ticker (e.g. 'ASELS'), clipped to the freeze date.

    The cache always holds the full PRICE_START..freeze range; `start`/`end` slice it.
    """
    return _load_history(
        yahoo_symbol(ticker), min(start, PRICE_START), start, end, freeze,
        fetcher, cache_dir, use_cache,
    )


def get_index_history(
    index: str = "XU100",
    start: date = PRICE_START,
    end: date = DATA_FREEZE_DATE,
    **kwargs,
) -> pd.DataFrame:
    """Benchmark/sector index history; accepts 'XU100' or a Yahoo symbol like 'XBANK.IS'."""
    symbol = INDEX_SYMBOLS.get(index, yahoo_symbol(index))
    return get_stock_history(symbol, start, end, **kwargs)


def adjusted_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Return OHLC scaled by adj_close/close so splits and dividends are consistent."""
    factor = (df["adj_close"] / df["close"]).fillna(1.0)
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = df[col] * factor
    out["volume"] = df["volume"]
    return out


def check_symbol_availability(
    symbols: Iterable[str], min_rows: int = 1, **kwargs
) -> pd.DataFrame:
    """Try to load each symbol; report availability, row count and date range."""
    rows = []
    for symbol in symbols:
        try:
            df = get_stock_history(symbol, **kwargs)
            ok = len(df) >= min_rows
            rows.append({
                "symbol": symbol, "available": ok, "rows": len(df),
                "first_date": df.index.min().date(), "last_date": df.index.max().date(),
                "error": None if ok else f"only {len(df)} rows",
            })
        except Exception as exc:  # report, do not abort the batch
            rows.append({"symbol": symbol, "available": False, "rows": 0,
                         "first_date": None, "last_date": None, "error": str(exc)})
    return pd.DataFrame(rows)
