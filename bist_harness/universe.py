"""Study universe, peer pool and sector peer-group construction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from bist_harness.settings import CONFIG_DIR

UNIVERSE_FILE = CONFIG_DIR / "universe.yaml"
EXPECTED_UNIVERSE_SIZE = 30

TIER_SECTOR = "sector"
TIER_BROAD = "broad_group"
TIER_INDEX = "sector_index"
TIER_NONE = "peer_too_small"


@dataclass(frozen=True)
class PeerGroup:
    """Peers used for one universe stock's sector-relative comparison.

    `peers` never contains the stock itself (leave-one-out). The sector-index tier is the
    exception: the index includes the stock, so `includes_self` is True and confidence is low.
    """

    ticker: str
    tier: str
    peers: tuple[str, ...]
    benchmark_index: str | None
    includes_self: bool
    confidence: str
    warning: str | None = None


def _read_config(path: Path | None = None) -> dict:
    with open(path or UNIVERSE_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _sector_to_broad(config: dict) -> dict[str, str]:
    mapping = {}
    for group, sectors in config["broad_groups"].items():
        for sector in sectors:
            mapping[sector] = group
    return mapping


def load_universe(path: Path | None = None, include_peer_pool: bool = True) -> pd.DataFrame:
    """Return universe (and optionally peer pool) as a validated DataFrame.

    Columns: ticker, yahoo, sector, broad_group, role ('universe' or 'peer_pool').
    """
    config = _read_config(path)
    broad = _sector_to_broad(config)
    rows = []
    for role in ("universe", "peer_pool") if include_peer_pool else ("universe",):
        for item in config.get(role, []):
            sector = item["sector"]
            if sector not in broad:
                raise ValueError(f"{item['ticker']}: sector {sector!r} has no broad group")
            rows.append(
                {
                    "ticker": item["ticker"],
                    "yahoo": item.get("yahoo", f"{item['ticker']}.IS"),
                    "sector": sector,
                    "broad_group": broad[sector],
                    "role": role,
                }
            )
    df = pd.DataFrame(rows)
    if df["ticker"].duplicated().any():
        dupes = df.loc[df["ticker"].duplicated(), "ticker"].tolist()
        raise ValueError(f"duplicate tickers: {dupes}")
    n_universe = int((df["role"] == "universe").sum())
    if n_universe != EXPECTED_UNIVERSE_SIZE:
        raise ValueError(f"expected {EXPECTED_UNIVERSE_SIZE} universe stocks, got {n_universe}")
    return df.reset_index(drop=True)


def load_sector_indices(path: Path | None = None) -> dict[str, str]:
    return dict(_read_config(path).get("sector_indices", {}))


def fundamental_priority(path: Path | None = None) -> list[str]:
    return list(_read_config(path).get("fundamental_priority", []))


def reporting_basis(path: Path | None = None) -> dict[str, str]:
    """Ticker -> reporting basis for the priority subset ('tms29' unless configured)."""
    cfg = _read_config(path)
    special = cfg.get("fundamental_reporting_basis", {}) or {}
    return {t: special.get(t, "tms29") for t in cfg.get("fundamental_priority", [])}


def build_sector_peer_groups(
    universe: pd.DataFrame | None = None,
    min_peers: int = 3,
    available: Iterable[str] | None = None,
    sector_indices: dict[str, str] | None = None,
) -> dict[str, PeerGroup]:
    """Build a leave-one-out peer group for every universe stock.

    Fallback chain: narrow sector -> broad group -> sector index (includes self, low
    confidence) -> peer_too_small. `available` restricts peers/indices to symbols that
    actually have usable data (tickers for stocks, Yahoo symbols for indices).
    """
    df = universe if universe is not None else load_universe()
    indices = sector_indices if sector_indices is not None else load_sector_indices()
    avail = set(available) if available is not None else None

    def usable(symbol: str) -> bool:
        return avail is None or symbol in avail

    pool = df[df["ticker"].map(usable)]
    groups: dict[str, PeerGroup] = {}
    for row in df[df["role"] == "universe"].itertuples():
        others = pool[pool["ticker"] != row.ticker]
        narrow = tuple(sorted(others.loc[others["sector"] == row.sector, "ticker"]))
        if len(narrow) >= min_peers:
            groups[row.ticker] = PeerGroup(row.ticker, TIER_SECTOR, narrow, None, False, "high")
            continue
        broad = tuple(sorted(others.loc[others["broad_group"] == row.broad_group, "ticker"]))
        if len(broad) >= min_peers:
            groups[row.ticker] = PeerGroup(
                row.ticker, TIER_BROAD, broad, None, False, "medium",
                warning=f"narrow sector has {len(narrow)} peers; using broad group",
            )
            continue
        index = indices.get(row.sector)
        if index and usable(index):
            groups[row.ticker] = PeerGroup(
                row.ticker, TIER_INDEX, (), index, True, "low",
                warning="sector index includes the stock itself; leave-one-out not possible",
            )
            continue
        groups[row.ticker] = PeerGroup(
            row.ticker, TIER_NONE, (), None, False, "none",
            warning="peer_too_small: excluded from sector-relative analysis",
        )
    return groups
