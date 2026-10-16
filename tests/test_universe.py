import pandas as pd
import pytest

from bist_harness.universe import (
    TIER_BROAD,
    TIER_INDEX,
    TIER_NONE,
    TIER_SECTOR,
    build_sector_peer_groups,
    fundamental_priority,
    load_sector_indices,
    load_universe,
)

PDF_TICKERS = {
    "ASELS", "TUPRS", "BIMAS", "THYAO", "AKBNK", "KCHOL", "EREGL", "TCELL", "CCOLA", "MGROS",
    "SASA", "TRALT", "FROTO", "ENKAI", "PGSUS", "MPARK", "EKGYO", "GUBRF", "TURSG", "ENJSA",
    "TTKOM", "OYAKC", "AKSEN", "ISMEN", "ARCLK", "ECILC", "MAVI", "PETKM", "TOASO", "KRDMD",
}


def test_universe_matches_assignment():
    df = load_universe(include_peer_pool=False)
    assert set(df["ticker"]) == PDF_TICKERS
    assert (df["yahoo"] == df["ticker"] + ".IS").all()


def test_peer_pool_is_disjoint_from_universe():
    df = load_universe()
    pool = set(df.loc[df.role == "peer_pool", "ticker"])
    assert pool and pool.isdisjoint(PDF_TICKERS)
    assert {"GARAN", "ISCTR", "YKBNK"} <= pool


def test_every_sector_has_index_and_broad_group():
    df = load_universe()
    indices = load_sector_indices()
    assert set(df["sector"]) <= set(indices)
    assert df["broad_group"].notna().all()


def test_fundamental_priority_subset():
    prio = fundamental_priority()
    assert len(prio) == 14
    assert set(prio) <= PDF_TICKERS


def test_peer_groups_are_leave_one_out():
    groups = build_sector_peer_groups()
    assert set(groups) == PDF_TICKERS
    for ticker, group in groups.items():
        assert ticker not in group.peers


def test_banking_example_uses_narrow_sector():
    akbnk = build_sector_peer_groups()["AKBNK"]
    assert akbnk.tier == TIER_SECTOR
    assert {"GARAN", "ISCTR", "YKBNK"} <= set(akbnk.peers)
    assert not akbnk.includes_self


def test_small_sector_falls_back_to_broad_group():
    tcell = build_sector_peer_groups()["TCELL"]
    assert tcell.tier == TIER_BROAD
    assert "TTKOM" in tcell.peers
    assert tcell.warning


def _toy_universe():
    rows = [
        ("A", "S1", "universe"),
        ("B", "S1", "peer_pool"),
        ("C", "S2", "peer_pool"),
        ("D", "S2", "peer_pool"),
    ]
    return pd.DataFrame(
        [
            {"ticker": t, "yahoo": f"{t}.IS", "sector": s, "broad_group": "G1", "role": r}
            for t, s, r in rows
        ]
    )


def test_index_fallback_is_flagged_includes_self():
    groups = build_sector_peer_groups(
        _toy_universe(), min_peers=3, available={"A", "B", "XS1.IS"},
        sector_indices={"S1": "XS1.IS"},
    )
    a = groups["A"]
    assert a.tier == TIER_INDEX
    assert a.includes_self is True
    assert a.confidence == "low"
    assert a.benchmark_index == "XS1.IS"


def test_no_fallback_yields_peer_too_small():
    groups = build_sector_peer_groups(
        _toy_universe(), min_peers=3, available={"A", "B"}, sector_indices={"S1": "XS1.IS"}
    )
    assert groups["A"].tier == TIER_NONE
    assert "peer_too_small" in groups["A"].warning


def test_broad_fallback_order_before_index():
    groups = build_sector_peer_groups(
        _toy_universe(), min_peers=3, sector_indices={"S1": "XS1.IS"}
    )
    assert groups["A"].tier == TIER_BROAD
    assert groups["A"].peers == ("B", "C", "D")


def test_duplicate_tickers_rejected(tmp_path):
    cfg = tmp_path / "u.yaml"
    cfg.write_text(
        "broad_groups: {G: [S]}\n"
        "universe:\n  - {ticker: A, sector: S}\n  - {ticker: A, sector: S}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_universe(cfg)
