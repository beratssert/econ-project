"""Frozen research dataset: cleaned prices, quality reports, peers, indicators, sector features.

Everything is derived from data frozen at DATA_FREEZE_DATE, so re-running the pipeline yields
the same dataset. Indicator frames are cached by the content hash of their input prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from bist_harness.data import market
from bist_harness.data.calendar import xist_calendar
from bist_harness.data.quality import (
    MIN_HISTORY,
    PriceQualityReport,
    check_price_history,
    clean_price_history,
)
from bist_harness.features.engineering import sector_relative_features
from bist_harness.indicators.registry import calculate_indicators
from bist_harness.settings import DATA_DIR
from bist_harness.universe import (
    PeerGroup,
    build_sector_peer_groups,
    load_sector_indices,
    load_universe,
)

INDICATOR_CACHE = DATA_DIR / "cache" / "indicators"
BENCHMARK = "XU100"


@dataclass
class ResearchDataset:
    universe: pd.DataFrame
    calendar: pd.DataFrame
    prices: dict[str, pd.DataFrame]
    benchmark: pd.DataFrame
    quality: dict[str, PriceQualityReport]
    peer_groups: dict[str, PeerGroup]
    unavailable: dict[str, str] = field(default_factory=dict)
    index_prices: dict[str, pd.DataFrame] = field(default_factory=dict)
    include_sr: bool = True
    _indicators: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    @property
    def universe_tickers(self) -> list[str]:
        return self.universe.loc[self.universe["role"] == "universe", "ticker"].tolist()

    def closes(self) -> dict[str, pd.Series]:
        return {t: df["adj_close"] for t, df in self.prices.items()}

    def indicators(self, ticker: str, cache_dir: Path | None = INDICATOR_CACHE) -> pd.DataFrame:
        if ticker in self._indicators:
            return self._indicators[ticker]
        df = self.prices[ticker]
        path = None
        if cache_dir is not None:
            version = market.content_hash(df)
            suffix = "" if self.include_sr else "_nosr"
            path = Path(cache_dir) / f"{ticker}_{version}{suffix}.parquet"
            if path.exists():
                self._indicators[ticker] = _text_as_object(pd.read_parquet(path))
                return self._indicators[ticker]
        ind = _text_as_object(calculate_indicators(df, include_sr=self.include_sr))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            ind.to_parquet(path)
        self._indicators[ticker] = ind
        return ind

    def sector_features(self, windows=(5, 10, 20, 60)) -> pd.DataFrame:
        return sector_relative_features(
            self.closes(), self.peer_groups, benchmark=self.benchmark["adj_close"],
            index_closes={s: d["adj_close"] for s, d in self.index_prices.items()},
            windows=windows,
        )

    def quality_table(self) -> pd.DataFrame:
        rows = []
        for t, r in self.quality.items():
            rows.append({"ticker": t, "status": r.status, "rows": r.rows,
                         "first_date": r.first_date, "last_date": r.last_date,
                         "coverage": r.coverage, "issues": sorted(r.codes())})
        for t, reason in self.unavailable.items():
            rows.append({"ticker": t, "status": "UNAVAILABLE", "rows": 0, "first_date": None,
                         "last_date": None, "coverage": 0.0, "issues": [reason]})
        return pd.DataFrame(rows)


def _text_as_object(df: pd.DataFrame) -> pd.DataFrame:
    """Use one dtype for label columns whether computed or read back from parquet."""
    text_cols = df.select_dtypes(["string", "object"]).columns
    return df.astype({c: object for c in text_cols})


def _load_clean(symbol: str, sessions: pd.DatetimeIndex, **kwargs) -> pd.DataFrame:
    raw = market.get_stock_history(symbol, **kwargs)
    return clean_price_history(raw, sessions)


def build_dataset(
    include_peer_pool: bool = True,
    include_sector_indices: bool = True,
    min_history: int = MIN_HISTORY,
    **market_kwargs,
) -> ResearchDataset:
    universe = load_universe(include_peer_pool=include_peer_pool)
    calendar = xist_calendar()
    sessions = calendar.index
    prices, quality, unavailable = {}, {}, {}
    for row in universe.itertuples():
        try:
            df = _load_clean(row.ticker, sessions, **market_kwargs)
        except Exception as exc:  # recorded, not fatal
            unavailable[row.ticker] = f"LOAD_FAILED: {exc}"
            continue
        report = check_price_history(df, row.ticker, sessions, expected_symbol=row.yahoo,
                                     min_history=min_history)
        quality[row.ticker] = report
        if report.status == "BLOCK":
            unavailable[row.ticker] = "HARD_QUALITY_BLOCK"
            continue
        prices[row.ticker] = df
    benchmark = clean_price_history(market.get_index_history(BENCHMARK, **market_kwargs),
                                    sessions)

    index_prices = {}
    if include_sector_indices:
        for symbol in sorted(set(load_sector_indices().values())):
            try:
                df = market.get_index_history(symbol, **market_kwargs)
            except Exception as exc:
                unavailable[symbol] = f"LOAD_FAILED: {exc}"
                continue
            if len(df) < min_history:
                unavailable[symbol] = f"SHORT_HISTORY: {len(df)} rows"
                continue
            index_prices[symbol] = clean_price_history(df, sessions)

    usable = {t for t, df in prices.items() if len(df) >= min_history} | set(index_prices)
    peer_groups = build_sector_peer_groups(universe, available=usable)
    return ResearchDataset(universe, calendar, prices, benchmark, quality, peer_groups,
                           unavailable, index_prices)
