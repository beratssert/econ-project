import numpy as np
import pandas as pd
import pytest

from bist_harness.reporting.figures import grouped_bars, line_chart


def test_line_chart_writes_png(tmp_path):
    idx = pd.bdate_range("2025-01-02", periods=50)
    series = {"A": pd.Series(np.linspace(1, 1.1, 50), index=idx),
              "XU100": pd.Series(np.linspace(1, 1.2, 50), index=idx)}
    path = line_chart(series, "Equity", "index", tmp_path / "eq.png", neutral={"XU100"})
    assert path.exists() and path.stat().st_size > 1000


def test_line_chart_rejects_too_many_series(tmp_path):
    idx = pd.bdate_range("2025-01-02", periods=5)
    series = {k: pd.Series(1.0, index=idx) for k in "ABCDE"}
    with pytest.raises(ValueError):
        line_chart(series, "t", "", tmp_path / "x.png")


def test_grouped_bars(tmp_path):
    df = pd.DataFrame({"h": ["H1", "H2"], "raw": [0.01, -0.02], "adjusted": [0.0, 0.005]})
    path = grouped_bars(df, "h", ["raw", "adjusted"], "Strength", "mean", tmp_path / "b.png")
    assert path.exists()
