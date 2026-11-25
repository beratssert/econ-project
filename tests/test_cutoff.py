import pandas as pd
import pytest
from conftest import make_tool_context

from bist_harness.cutoff import cut_context, cut_frame, truncate_dataset
from bist_harness.tools.service import ToolService

CUT = "2026-09-10"


@pytest.fixture(scope="module")
def ctx():
    return make_tool_context()


@pytest.fixture(scope="module")
def cut(ctx):
    return cut_context(ctx, CUT)


def test_cut_frame_keeps_attrs_and_marks_cutoff(ctx):
    df = ctx.dataset.prices["AKBNK"]
    out = cut_frame(df, CUT)
    assert out.index.max() <= pd.Timestamp(CUT)
    assert out.attrs["metadata"]["analysis_cutoff"] == CUT
    assert "analysis_cutoff" not in df.attrs["metadata"]  # original untouched


def test_dataset_ends_at_cutoff(ctx, cut):
    t = pd.Timestamp(CUT)
    ds = cut.dataset
    assert all(df.index.max() <= t for df in ds.prices.values())
    assert ds.benchmark.index.max() <= t
    assert ds.calendar.index.max() <= t
    assert ds.quality["AKBNK"].last_date <= t.date()
    assert ds.quality["AKBNK"].rows == len(ds.prices["AKBNK"])
    assert ctx.dataset.prices["AKBNK"].index.max() > t  # source not mutated


def test_point_in_time_tables_are_cut(ctx, cut):
    t = pd.Timestamp(CUT)
    assert cut.analysis_date.isoformat() == CUT
    for frame in (cut.fundamentals, cut.fundamental_changes, cut.news,
                  *cut.macro_observations.values()):
        assert (pd.to_datetime(frame["available_from"]) <= t).all()
    later = ctx.fundamentals[ctx.fundamentals["available_from"] > t]
    assert len(cut.fundamentals) == len(ctx.fundamentals) - len(later)


def test_tools_cannot_see_beyond_cutoff(cut):
    svc = ToolService(cut)
    out = svc.call("get_stock_history", ticker="AKBNK", start="2026-01-01", end=CUT)
    assert out["last_date"] <= CUT
    assert svc.call("calculate_indicators", ticker="AKBNK", as_of=CUT)["as_of"] <= CUT


def test_truncate_dataset_is_idempotent(cut):
    again = truncate_dataset(cut.dataset, CUT)
    assert again.prices["THYAO"].equals(cut.dataset.prices["THYAO"])


def test_tool_service_rejects_dates_after_cutoff(cut):
    from bist_harness.tools.service import ToolError

    svc = ToolService(cut)
    for tool, args in [
        ("get_stock_history", {"ticker": "AKBNK", "start": "2026-01-01", "end": "2026-09-11"}),
        ("calculate_indicators", {"ticker": "AKBNK", "as_of": "2026-10-01"}),
        ("get_macro_context", {"as_of": "2026-12-31"}),
        ("run_backtest", {"variant": "A", "start": "2025-01-02", "end": "2026-10-16"}),
    ]:
        with pytest.raises(ToolError, match="after the analysis date"):
            svc.call(tool, **args)
    with pytest.raises(ToolError, match="bad date"):
        svc.call("calculate_indicators", ticker="AKBNK", as_of="10/09/2026x")
    with pytest.raises(ToolError, match="start is after end"):
        svc.call("get_stock_history", ticker="AKBNK", start="2026-05-01", end="2026-01-01")
    out = svc.call("calculate_indicators", ticker="AKBNK", as_of=CUT)
    assert out["data_cutoff"] == CUT


def test_no_cutoff_keeps_previous_behaviour(ctx):
    svc = ToolService(ctx)
    out = svc.call("calculate_indicators", ticker="AKBNK", as_of="2026-10-16")
    assert "data_cutoff" not in out


def _perturbed(ctx):
    """Same context with every post-cut-off observation changed."""
    import copy

    import numpy as np

    t = pd.Timestamp(CUT)
    bad = copy.copy(ctx)
    ds = copy.copy(ctx.dataset)
    rng = np.random.default_rng(0)
    prices = {}
    for k, df in ds.prices.items():
        df2 = df.copy()
        after = df2.index > t
        for col in ("open", "high", "low", "close", "adj_close"):
            df2.loc[after, col] *= rng.uniform(0.5, 1.5, after.sum())
        df2.attrs = df.attrs
        prices[k] = df2
    ds.prices = prices
    bench = ds.benchmark.copy()
    bench.loc[bench.index > t, ["close", "adj_close"]] *= 3
    ds.benchmark = bench
    bad.dataset = ds
    macro = {}
    for k, v in ctx.macro_observations.items():
        v2 = v.copy()
        v2.loc[v2["available_from"] > t, "value"] *= 10
        macro[k] = v2
    bad.macro_observations = macro
    return bad


def test_outputs_do_not_depend_on_post_cutoff_data(ctx):
    clean = ToolService(cut_context(ctx, CUT))
    dirty = ToolService(cut_context(_perturbed(ctx), CUT))
    calls = [
        ("get_stock_history", {"ticker": "THYAO", "start": "2025-01-01", "end": CUT}),
        ("calculate_indicators", {"ticker": "THYAO", "as_of": CUT}),
        ("detect_reversal_events", {"ticker": "THYAO", "event_type": "bb_lower_touch",
                                    "as_of": CUT, "horizon": 5}),
        ("rank_sector_relative_strength", {"ticker": "AKBNK", "as_of": CUT}),
        ("test_weekday_pattern", {"ticker": "THYAO", "weekday": "Mon", "start": "2025-01-01",
                                  "end": CUT}),
        ("get_macro_context", {"as_of": CUT}),
        ("calculate_fundamental_change", {"ticker": "THYAO", "as_of": CUT}),
    ]
    for tool, args in calls:
        a, b = clean.call(tool, **args), dirty.call(tool, **args)
        assert a == b, tool
