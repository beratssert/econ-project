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
