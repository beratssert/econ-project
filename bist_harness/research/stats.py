"""Statistical tools for event and calendar research.

Events are not independent: forward windows overlap and many stocks fire on the same day.
Inference therefore relies on day-clustered bootstrap (all events of a date resampled together),
stationary block bootstrap for time series, permutation/random baselines, and Benjamini-Hochberg
FDR within each pre-registered hypothesis family. Every summary reports the effective sample
size (unique event dates).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

MIN_EVENTS = 30
MIN_EFFECTIVE = 20


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def binom_pvalue(successes: int, n: int, p0: float = 0.5, alternative: str = "greater") -> float:
    if n == 0:
        return np.nan
    alt = {"two-sided": "two-sided", "greater": "greater", "less": "less"}[alternative]
    return float(stats.binomtest(successes, n, p0, alternative=alt).pvalue)


def bh_fdr(pvalues, alpha: float = 0.10) -> pd.DataFrame:
    """Benjamini-Hochberg adjusted q-values and rejection flags (NaN p-values ignored)."""
    p = pd.Series(pvalues, dtype=float)
    valid = p.dropna()
    m = len(valid)
    q = pd.Series(np.nan, index=p.index)
    if m:
        order = valid.sort_values()
        ranked = order.values * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(ranked[::-1])[::-1]
        q.loc[order.index] = np.minimum(adj, 1.0)
    return pd.DataFrame({"p": p, "q": q, "reject": q <= alpha})


def effective_n(dates) -> int:
    return int(pd.Series(pd.to_datetime(pd.Series(dates))).nunique())


def cluster_bootstrap(
    values,
    clusters,
    n_boot: int = 2000,
    seed: int = 0,
    stat=np.mean,
) -> np.ndarray:
    """Bootstrap distribution of `stat`, resampling whole clusters with replacement."""
    df = pd.DataFrame({"v": np.asarray(values, dtype=float), "c": np.asarray(clusters)}).dropna()
    groups = [g["v"].to_numpy() for _, g in df.groupby("c")]
    k = len(groups)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, k, k)
        out[i] = stat(np.concatenate([groups[j] for j in pick]))
    return out


def stationary_block_bootstrap(
    values, mean_block: float = 5.0, n_boot: int = 2000, seed: int = 0, stat=np.mean
) -> np.ndarray:
    """Politis-Romano stationary bootstrap (geometric block lengths, circular wrap)."""
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        for t in range(1, n):
            idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
        out[b] = stat(x[idx])
    return out


def bootstrap_pvalue(observed: float, centered_dist: np.ndarray, alternative: str) -> float:
    """p-value from a bootstrap distribution of the statistic under the null (centered)."""
    if alternative == "greater":
        return float((np.sum(centered_dist >= observed) + 1) / (len(centered_dist) + 1))
    if alternative == "less":
        return float((np.sum(centered_dist <= observed) + 1) / (len(centered_dist) + 1))
    return float((np.sum(np.abs(centered_dist) >= abs(observed)) + 1) / (len(centered_dist) + 1))


def random_baseline_pvalue(
    observed_mean: float,
    pool,
    n_events: int,
    n_draws: int = 2000,
    seed: int = 0,
    alternative: str = "greater",
) -> float:
    """Compare an event mean with means of random same-size draws from an unconditional pool."""
    pool = np.asarray(pd.Series(pool).dropna(), dtype=float)
    if n_events == 0 or len(pool) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    draws = np.array([pool[rng.integers(0, len(pool), n_events)].mean()
                      for _ in range(n_draws)])
    return bootstrap_pvalue(observed_mean - pool.mean(), draws - pool.mean(), alternative)


def permutation_pvalue(a, b, n_perm: int = 2000, seed: int = 0,
                       alternative: str = "two-sided") -> float:
    """Permutation test for mean(a) - mean(b)."""
    a = np.asarray(pd.Series(a).dropna(), dtype=float)
    b = np.asarray(pd.Series(b).dropna(), dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    observed = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        diffs[i] = perm[: len(a)].mean() - perm[len(a):].mean()
    return bootstrap_pvalue(observed, diffs, alternative)


@dataclass
class OutcomeSummary:
    n: int
    effective_n: int
    mean: float
    median: float
    hit_rate: float
    hit_ci_low: float
    hit_ci_high: float
    mean_ci_low: float
    mean_ci_high: float
    p_cluster_bootstrap: float
    p_ttest: float
    p_binom: float
    small_sample: bool

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_outcomes(
    values,
    dates,
    alternative: str = "greater",
    hit_sign: float = 1.0,
    n_boot: int = 2000,
    seed: int = 0,
) -> OutcomeSummary:
    """Summary of event outcomes with day-clustered inference.

    hit_sign=+1 counts positive outcomes as hits, -1 counts negative ones (bearish events).
    """
    df = pd.DataFrame({"v": np.asarray(values, dtype=float),
                       "d": pd.to_datetime(pd.Series(dates)).values}).dropna()
    n = len(df)
    eff = effective_n(df["d"])
    if n == 0:
        return OutcomeSummary(0, 0, *[np.nan] * 10, True)
    hits = int((df["v"] * hit_sign > 0).sum())
    lo, hi = wilson_ci(hits, n)
    mean = float(df["v"].mean())
    if eff >= 2:
        dist = cluster_bootstrap(df["v"], df["d"], n_boot, seed)
        ci = (float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5)))
        centered = dist - dist.mean()
        p_boot = bootstrap_pvalue(mean, centered, alternative)
    else:
        ci, p_boot = (np.nan, np.nan), np.nan
    p_t = float(stats.ttest_1samp(df["v"], 0.0, alternative=alternative).pvalue) if n > 1 \
        else np.nan
    if alternative == "two-sided":
        binom_alt = "two-sided"
    else:  # hits are sign-adjusted: expect more hits when the mean moves the hit way
        binom_alt = "greater" if (alternative == "greater") == (hit_sign > 0) else "less"
    p_b = binom_pvalue(hits, n, 0.5, binom_alt)
    return OutcomeSummary(
        n=n, effective_n=eff, mean=mean, median=float(df["v"].median()),
        hit_rate=hits / n, hit_ci_low=lo, hit_ci_high=hi,
        mean_ci_low=ci[0], mean_ci_high=ci[1],
        p_cluster_bootstrap=p_boot, p_ttest=p_t, p_binom=p_b,
        small_sample=n < MIN_EVENTS or eff < MIN_EFFECTIVE,
    )
