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
    out = svc.call("get_stock_history", ticker="AKBNK", start="2026-01-01", end="2026-10-16")
    assert out["last_date"] <= CUT
    assert svc.call("calculate_indicators", ticker="AKBNK", as_of="2026-10-16")["as_of"] <= CUT


def test_truncate_dataset_is_idempotent(cut):
    again = truncate_dataset(cut.dataset, CUT)
    assert again.prices["THYAO"].equals(cut.dataset.prices["THYAO"])
