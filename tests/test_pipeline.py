import zlib

import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from bist_harness.data.calendar import xist_calendar
from bist_harness.pipeline import build_dataset
from bist_harness.universe import TIER_SECTOR


def fake_fetcher_factory(short=(), broken=()):
    sessions = xist_calendar().index

    def fetch(symbol, start, end):
        if symbol in broken:
            raise RuntimeError("404")
        n = 30 if symbol in short else len(sessions)
        df = make_ohlcv(n, seed=zlib.crc32(symbol.encode()) % 10_000)
        df.index = sessions[-n:]
        return df

    return fetch


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    cache = tmp_path_factory.mktemp("market")
    fetch = fake_fetcher_factory(short={"XBANK.IS"}, broken={"HALKB.IS"})
    return build_dataset(fetcher=fetch, cache_dir=cache)


def test_dataset_loads_universe_and_benchmark(dataset):
    assert len(dataset.universe_tickers) == 30
    assert set(dataset.universe_tickers) <= set(dataset.prices)
    assert len(dataset.benchmark) > 1000
    assert dataset.benchmark.index.max() <= pd.Timestamp("2026-10-16")


def test_unavailable_symbols_recorded(dataset):
    assert dataset.unavailable["HALKB"].startswith("LOAD_FAILED")
    assert dataset.unavailable["XBANK.IS"].startswith("SHORT_HISTORY")
    table = dataset.quality_table()
    assert "UNAVAILABLE" in set(table["status"])


def test_peer_groups_exclude_unavailable(dataset):
    akbnk = dataset.peer_groups["AKBNK"]
    assert akbnk.tier == TIER_SECTOR
    assert "HALKB" not in akbnk.peers and "GARAN" in akbnk.peers


def test_indicator_cache_roundtrip(dataset, tmp_path):
    first = dataset.indicators("ASELS", cache_dir=tmp_path)
    dataset._indicators.clear()
    second = dataset.indicators("ASELS", cache_dir=tmp_path)
    assert list(tmp_path.glob("ASELS_*.parquet"))
    pd.testing.assert_frame_equal(first, second)


def test_sector_features_cover_universe(dataset):
    feats = dataset.sector_features(windows=(20,))
    assert set(dataset.universe_tickers) <= set(feats["ticker"])
    row = feats[(feats.ticker == "AKBNK")].dropna(subset=["lag_score"]).iloc[-1]
    assert np.isfinite(row.lag_score) and row.n_peers >= 3
