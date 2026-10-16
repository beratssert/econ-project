import numpy as np
import pandas as pd
import pytest

from bist_harness.features.engineering import sector_relative_features
from bist_harness.research.sector import (
    apply_family_fdr,
    attach_outcomes,
    catchup_signals,
    classify_laggard,
    compare_groups,
    evaluate_catchup,
    false_positives,
    forward_relative_returns,
    rank_sector_laggards,
    thin_signals,
)
from bist_harness.universe import TIER_SECTOR, PeerGroup


def mean_reverting_sector(n=400, seed=0):
    """Five stocks sharing a strong sector trend; idiosyncratic deviations mean-revert."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    sector = np.cumsum(0.001 + 0.01 * rng.standard_normal(n))
    closes = {}
    for t in "ABCDE":
        dev = np.zeros(n)
        for k in range(1, n):  # AR(1) deviation -> laggards catch up
            dev[k] = 0.85 * dev[k - 1] + 0.02 * rng.standard_normal()
        closes[t] = pd.Series(100 * np.exp(sector + dev), index=idx)
    groups = {t: PeerGroup(t, TIER_SECTOR, tuple(x for x in "ABCDE" if x != t), None, False,
                           "high") for t in "ABCDE"}
    return closes, groups, idx


@pytest.fixture(scope="module")
def setup():
    closes, groups, idx = mean_reverting_sector()
    long = sector_relative_features(closes, groups, windows=(5, 20))
    outcomes = forward_relative_returns(closes, groups, horizons=(5, 10))
    return closes, groups, idx, long, outcomes


def test_forward_relative_returns_definition(setup):
    closes, groups, idx, _, outcomes = setup
    row = outcomes[(outcomes.ticker == "A") & (outcomes.horizon == 5)].iloc[10]
    d = row.date
    i = idx.get_loc(d)
    fwd = {t: closes[t].iloc[i + 5] / closes[t].iloc[i] - 1 for t in "ABCDE"}
    assert row.fwd_rel == pytest.approx(fwd["A"] - np.median([fwd[t] for t in "BCDE"]))
    last = outcomes[(outcomes.ticker == "A") & (outcomes.horizon == 5)].tail(5)
    assert last["fwd_rel"].isna().all()  # right edge


def test_rank_labels(setup):
    _, _, idx, long, _ = setup
    snap = rank_sector_laggards(long, idx[100], window=20)
    assert len(snap) == 5
    assert snap.iloc[0]["label"] == "laggard" and snap.iloc[-1]["label"] == "leader"
    assert snap["lag_score"].is_monotonic_increasing


def test_catchup_signals_require_strong_sector(setup):
    _, _, _, long, _ = setup
    sig = catchup_signals(long, 20)
    assert (sig["peer_rank_pct"] <= 0.2).all() and (sig["peer_median_ret"] > 0).all()
    weak = catchup_signals(long, 20, require_sector_strong=False)
    assert len(weak) >= len(sig)


def test_thin_signals_cooldown(setup):
    _, _, idx, long, _ = setup
    sig = catchup_signals(long, 20)
    thinned = thin_signals(sig, idx, 10)
    for _, grp in thinned.groupby("ticker"):
        assert (grp["bar"].diff().dropna() >= 10).all()
    assert thinned.attrs["raw_signals"] == len(sig)


def test_mean_reversion_detected(setup):
    _, _, idx, long, outcomes = setup
    table = evaluate_catchup(long, outcomes, idx, windows=(20,), horizons=(10,), n_boot=300)
    row = table.iloc[0]
    assert row["n"] > 20
    assert row["mean"] > 0 and row["hit_rate"] > 0.5
    assert row["false_positive_rate"] == pytest.approx(1 - row["hit_rate"])
    assert row["p_cluster_bootstrap"] < 0.1


def test_period_filter(setup):
    _, _, idx, long, outcomes = setup
    full = evaluate_catchup(long, outcomes, idx, windows=(20,), horizons=(5,), n_boot=100)
    half = evaluate_catchup(long, outcomes, idx, windows=(20,), horizons=(5,), n_boot=100,
                            period=(idx[0], idx[200]))
    assert half.iloc[0]["n"] < full.iloc[0]["n"]


def test_fdr_and_group_comparison(setup):
    _, _, idx, long, outcomes = setup
    table = apply_family_fdr(evaluate_catchup(long, outcomes, idx, windows=(5, 20),
                                              horizons=(5, 10), n_boot=100))
    assert {"q_value", "fdr_reject"} <= set(table.columns)
    ev = attach_outcomes(thin_signals(catchup_signals(long, 20), idx, 10), outcomes, 10)
    ev = ev.dropna(subset=["fwd_rel"])
    ev["confirmed"] = ev["ret"] > ev["ret"].median()
    comp = compare_groups(ev, "confirmed", n_boot=100)
    assert set(comp["confirmed"]) == {False, True}
    fp = false_positives(ev)
    assert (fp["fwd_rel"] < 0).all()


def test_classify_laggard():
    assert classify_laggard(-0.1, False) == "structural"
    assert classify_laggard(0.05, True) == "temporary"
    assert classify_laggard(None, None) == "unknown"
