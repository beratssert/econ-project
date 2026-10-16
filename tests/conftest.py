import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n: int = 400, seed: int = 7, start: str = "2023-01-02") -> pd.DataFrame:
    """Synthetic random-walk OHLCV with trends and volatility clusters."""
    rng = np.random.default_rng(seed)
    vol = 0.01 + 0.02 * (np.sin(np.arange(n) / 40) ** 2)
    drift = 0.002 * np.sign(np.sin(np.arange(n) / 60))
    ret = drift + vol * rng.standard_normal(n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = close * np.exp(0.003 * rng.standard_normal(n))
    high = np.maximum(open_, close) * (1 + np.abs(0.01 * rng.standard_normal(n)))
    low = np.minimum(open_, close) * (1 - np.abs(0.01 * rng.standard_normal(n)))
    volume = rng.lognormal(13, 0.4, n)
    idx = pd.bdate_range(start, periods=n, name="date")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "adj_close": close, "volume": volume}, index=idx)


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


def assert_truncation_invariant(func, df: pd.DataFrame, points=None, atol: float = 1e-9):
    """f(df[:t+1]) at t must equal f(df) at t: no value may depend on future rows."""
    full = func(df)
    full = full.to_frame() if isinstance(full, pd.Series) else full
    points = points or [len(df) // 4, len(df) // 2, (3 * len(df)) // 4, len(df) - 2]
    for t in points:
        part = func(df.iloc[: t + 1])
        part = part.to_frame() if isinstance(part, pd.Series) else part
        a, b = part.iloc[-1], full.iloc[t]
        for col in full.columns:
            x, y = a[col], b[col]
            if isinstance(x, (float, np.floating)) or isinstance(y, (float, np.floating)):
                if pd.isna(x) and pd.isna(y):
                    continue
                assert abs(float(x) - float(y)) <= atol, (col, t, x, y)
            else:
                assert (pd.isna(x) and pd.isna(y)) or x == y, (col, t, x, y)


def make_tool_context(n: int = 520):
    """Small synthetic ToolContext: banks (AKBNK + 3 peers) and THYAO, ending at freeze."""
    from pathlib import Path

    from bist_harness.data.calendar import annotate_calendar
    from bist_harness.data.fundamentals import load_fundamentals
    from bist_harness.data.macro import assign_available_from, load_csv_series
    from bist_harness.data.news import extract_news_events, load_news_events
    from bist_harness.data.quality import check_price_history
    from bist_harness.pipeline import ResearchDataset
    from bist_harness.tools.context import fundamentals_for
    from bist_harness.tools.service import ToolContext
    from bist_harness.universe import build_sector_peer_groups, load_universe

    sessions = pd.bdate_range(end="2026-10-16", periods=n, name="date")
    universe = load_universe()
    keep = ["AKBNK", "GARAN", "ISCTR", "YKBNK", "THYAO", "PGSUS", "TAVHL", "CLEBI", "TUPRS"]
    universe = universe[universe.ticker.isin(keep)].reset_index(drop=True)
    prices, quality = {}, {}
    for i, t in enumerate(keep):
        df = make_ohlcv(n, seed=100 + i)
        df.index = sessions
        df.attrs["metadata"] = {"symbol": f"{t}.IS", "version": f"v{i}", "source": "synthetic"}
        prices[t] = df
        quality[t] = check_price_history(df, t, sessions, expected_symbol=f"{t}.IS",
                                         expected_start=sessions[0].date(),
                                         freeze=sessions[-1].date())
    bench = make_ohlcv(n, seed=99)
    bench.index = sessions
    groups = build_sector_peer_groups(universe, available=set(keep))
    ds = ResearchDataset(universe, annotate_calendar(sessions), prices, bench, quality, groups,
                         include_sr=False)
    fix = Path(__file__).parent / "fixtures"
    metrics, changes = fundamentals_for(ds, load_fundamentals([fix / "fundamentals_sample.csv"]))
    policy = load_csv_series("data/manual/macro/tcmb_policy_rate.csv", "effective_date",
                             "policy_rate")
    usd = pd.Series(np.linspace(30, 45, n), index=sessions)
    macro = {"policy_rate": assign_available_from(policy, "same_session", sessions),
             "usd_try": assign_available_from(usd, "same_session", sessions)}
    macro_config = {"series": {
        "policy_rate": {"release_rule": "same_session", "stale_after_days": None},
        "usd_try": {"release_rule": "same_session", "stale_after_days": 7}},
        "fx_stress_threshold_20d": 0.05}
    news = extract_news_events(load_news_events([fix / "news_sample.csv"]), universe, sessions)
    return ToolContext(dataset=ds, fundamentals=metrics, fundamental_changes=changes,
                       macro_observations=macro, macro_config=macro_config, news=news,
                       priority_tickers=["AKBNK", "THYAO", "TUPRS"])
