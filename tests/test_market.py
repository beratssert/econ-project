from datetime import date

import numpy as np
import pandas as pd
import pytest

from bist_harness.data.market import (
    MarketDataError,
    adjusted_ohlc,
    check_symbol_availability,
    content_hash,
    get_index_history,
    get_stock_history,
    normalize_ohlcv,
    yahoo_symbol,
)

FREEZE = date(2026, 10, 16)


def make_raw(start="2026-09-01", end="2026-10-30", tz=None, multi=False):
    idx = pd.bdate_range(start, end, tz=tz)
    n = len(idx)
    close = 100 + np.arange(n, dtype=float)
    df = pd.DataFrame(
        {
            "Open": close - 0.5, "High": close + 1, "Low": close - 1, "Close": close,
            "Adj Close": close * 0.9, "Volume": np.full(n, 1_000.0),
        },
        index=idx,
    )
    if multi:
        df.columns = pd.MultiIndex.from_product([df.columns, ["ASELS.IS"]])
    return df


class CountingFetcher:
    def __init__(self, raw=None, fail=None):
        self.raw = raw if raw is not None else make_raw()
        self.fail = fail or set()
        self.calls = []

    def __call__(self, symbol, start, end):
        self.calls.append((symbol, start, end))
        if symbol in self.fail:
            raise RuntimeError("404")
        return self.raw


def test_yahoo_symbol_mapping():
    assert yahoo_symbol("ASELS") == "ASELS.IS"
    assert yahoo_symbol("XBANK.IS") == "XBANK.IS"
    assert yahoo_symbol("USDTRY=X") == "USDTRY=X"


def test_normalize_handles_multiindex_and_timezone():
    df = normalize_ohlcv(make_raw(tz="Europe/Istanbul", multi=True))
    assert list(df.columns) == ["open", "high", "low", "close", "adj_close", "volume"]
    assert df.index.tz is None and df.index.name == "date"
    assert df.index.is_monotonic_increasing


def test_normalize_missing_columns_raises():
    with pytest.raises(MarketDataError):
        normalize_ohlcv(pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2025-01-02"])))


def test_rows_after_freeze_are_dropped(tmp_path):
    df = get_stock_history("ASELS", date(2026, 9, 1), FREEZE, fetcher=CountingFetcher(),
                           cache_dir=tmp_path)
    assert df.index.max() <= pd.Timestamp(FREEZE)
    assert df.attrs["metadata"]["freeze_date"] == "2026-10-16"


def test_end_after_freeze_is_clipped(tmp_path):
    df = get_stock_history("ASELS", date(2026, 9, 1), date(2026, 12, 31),
                           fetcher=CountingFetcher(), cache_dir=tmp_path)
    assert df.index.max() == pd.Timestamp("2026-10-16")


def test_cache_hit_avoids_second_fetch(tmp_path):
    fetcher = CountingFetcher()
    a = get_stock_history("ASELS", date(2026, 9, 1), fetcher=fetcher, cache_dir=tmp_path)
    b = get_stock_history("ASELS", date(2026, 9, 15), fetcher=fetcher, cache_dir=tmp_path)
    assert len(fetcher.calls) == 1
    assert b.index.min() >= pd.Timestamp("2026-09-15")
    assert a.attrs["metadata"]["version"] == b.attrs["metadata"]["version"]


def test_metadata_fields(tmp_path):
    meta = get_stock_history("ASELS", date(2026, 9, 1), fetcher=CountingFetcher(),
                             cache_dir=tmp_path).attrs["metadata"]
    for key in ("symbol", "source", "fetched_at", "auto_adjust", "rows", "version"):
        assert key in meta
    assert meta["symbol"] == "ASELS.IS" and meta["auto_adjust"] is False


def test_index_history_maps_xu100(tmp_path):
    fetcher = CountingFetcher()
    get_index_history("XU100", date(2026, 9, 1), fetcher=fetcher, cache_dir=tmp_path)
    assert fetcher.calls[0][0] == "XU100.IS"


def test_empty_response_raises(tmp_path):
    fetcher = CountingFetcher(raw=make_raw().iloc[:0])
    with pytest.raises(MarketDataError, match="no data"):
        get_stock_history("ASELS", fetcher=fetcher, cache_dir=tmp_path)


def test_content_hash_is_stable_and_sensitive():
    df = normalize_ohlcv(make_raw())
    assert content_hash(df) == content_hash(df.copy())
    changed = df.copy()
    changed.iloc[0, 0] += 0.01
    assert content_hash(changed) != content_hash(df)


def test_adjusted_ohlc_scales_prices_not_volume():
    df = normalize_ohlcv(make_raw())
    adj = adjusted_ohlc(df)
    assert np.allclose(adj["close"], df["adj_close"])
    assert np.allclose(adj["open"], df["open"] * 0.9)
    assert (adj["volume"] == df["volume"]).all()


def test_availability_report(tmp_path):
    fetcher = CountingFetcher(fail={"XNONE.IS"})
    report = check_symbol_availability(
        ["ASELS", "XNONE.IS"], fetcher=fetcher, cache_dir=tmp_path, start=date(2026, 9, 1)
    )
    ok = report.set_index("symbol")
    assert bool(ok.loc["ASELS", "available"]) is True
    assert bool(ok.loc["XNONE.IS", "available"]) is False
    assert "404" in ok.loc["XNONE.IS", "error"]


@pytest.mark.network
def test_live_xu100_download(tmp_path):
    df = get_index_history("XU100", date(2025, 1, 1), cache_dir=tmp_path)
    assert len(df) > 200
