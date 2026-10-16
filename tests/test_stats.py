import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from bist_harness.research.stats import (
    bh_fdr,
    binom_pvalue,
    bootstrap_pvalue,
    cluster_bootstrap,
    effective_n,
    permutation_pvalue,
    random_baseline_pvalue,
    stationary_block_bootstrap,
    summarize_outcomes,
    wilson_ci,
)


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(15, 24)
    assert lo == pytest.approx(0.4269, abs=1e-3)
    assert hi == pytest.approx(0.7884, abs=1e-3)
    assert all(np.isnan(v) for v in wilson_ci(0, 0))


def test_wilson_zero_successes_upper_bound():
    lo, hi = wilson_ci(0, 100)
    assert lo == pytest.approx(0, abs=1e-12) and hi == pytest.approx(0.037, abs=1e-3)


def test_binom_pvalue():
    assert binom_pvalue(15, 24) == pytest.approx(sps.binomtest(15, 24, 0.5, "greater").pvalue)


def test_bh_fdr_matches_reference():
    p = [0.01, 0.04, 0.03, 0.20, np.nan]
    out = bh_fdr(p, alpha=0.05)
    # sorted p: .01,.03,.04,.20 -> q = .04, .0533, .0533, .20
    assert out["q"].tolist()[:4] == pytest.approx([0.04, 0.05333, 0.05333, 0.2], abs=1e-4)
    assert out["reject"].tolist()[:4] == [True, False, False, False]
    assert np.isnan(out["q"].iloc[4])


def test_effective_n_counts_unique_dates():
    assert effective_n(["2025-01-02", "2025-01-02", "2025-01-03"]) == 2


def test_cluster_bootstrap_wider_than_iid_when_clustered():
    rng = np.random.default_rng(1)
    day_shock = rng.normal(0, 0.03, 40)
    values = np.concatenate([s + rng.normal(0, 0.005, 10) for s in day_shock])
    clusters = np.repeat(np.arange(40), 10)
    clustered = cluster_bootstrap(values, clusters, 1000, seed=2)
    iid = cluster_bootstrap(values, np.arange(len(values)), 1000, seed=2)
    assert clustered.std() > 2 * iid.std()


def test_stationary_block_bootstrap_shape_and_center():
    x = np.random.default_rng(0).normal(0.001, 0.01, 300)
    dist = stationary_block_bootstrap(x, 5, n_boot=300, seed=1)
    assert len(dist) == 300
    assert abs(dist.mean() - x.mean()) < 0.001


def test_bootstrap_pvalue_directions():
    null = np.random.default_rng(0).normal(0, 1, 5000)
    assert bootstrap_pvalue(3.0, null, "greater") < 0.01
    assert bootstrap_pvalue(3.0, null, "less") > 0.99
    assert bootstrap_pvalue(-3.0, null, "two-sided") < 0.01


def test_random_baseline_detects_shifted_events():
    rng = np.random.default_rng(0)
    pool = rng.normal(0, 0.02, 5000)
    events = rng.normal(0.01, 0.02, 100)
    assert random_baseline_pvalue(events.mean(), pool, 100, seed=1) < 0.01
    assert random_baseline_pvalue(pool[:100].mean(), pool, 100, seed=1) > 0.05


def test_permutation_pvalue():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 50), rng.normal(0, 1, 50)
    assert permutation_pvalue(a, b, 1000) < 0.01
    assert np.isnan(permutation_pvalue([], b))


def test_summarize_outcomes_bullish():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2021-01-04", periods=60).repeat(2)
    values = rng.normal(0.01, 0.02, 120)
    s = summarize_outcomes(values, dates, "greater", n_boot=500)
    assert s.n == 120 and s.effective_n == 60
    assert s.mean_ci_low < s.mean < s.mean_ci_high
    assert s.p_cluster_bootstrap < 0.05 and not s.small_sample
    assert 0 <= s.hit_ci_low <= s.hit_rate <= s.hit_ci_high <= 1


def test_summarize_outcomes_bearish_hits_and_small_sample():
    values = [-0.02, -0.01, 0.005, -0.03]
    dates = pd.bdate_range("2021-01-04", periods=4)
    s = summarize_outcomes(values, dates, "less", hit_sign=-1, n_boot=200)
    assert s.hit_rate == 0.75
    assert s.small_sample


def test_summarize_outcomes_empty():
    s = summarize_outcomes([], [])
    assert s.n == 0 and s.small_sample
