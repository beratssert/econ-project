import shutil
from datetime import date

import pandas as pd
import pytest
from conftest import make_ohlcv

from bist_harness.data.calendar import annotate_calendar
from bist_harness.data.quality import check_price_history
from bist_harness.pipeline import ResearchDataset
from bist_harness.research.preregistration import (
    HYPOTHESES_FILE,
    TestWindowAlreadyOpened,
    TestWindowGuard,
    write_lock,
)
from bist_harness.research.runner import (
    family_tables,
    prepare_inputs,
    run_family,
    write_family_report,
)
from bist_harness.universe import build_sector_peer_groups, load_universe


@pytest.fixture(scope="module")
def inputs():
    sessions = pd.bdate_range("2022-06-01", "2025-06-30", name="date")
    keep = ["AKBNK", "GARAN", "ISCTR", "YKBNK", "THYAO", "PGSUS", "TAVHL", "CLEBI"]
    universe = load_universe()
    universe = universe[universe.ticker.isin(keep)].reset_index(drop=True)
    prices, quality = {}, {}
    for i, t in enumerate(keep):
        df = make_ohlcv(len(sessions), seed=200 + i)
        df.index = sessions
        prices[t] = df
        quality[t] = check_price_history(df, t, sessions)
    bench = make_ohlcv(len(sessions), seed=7)
    bench.index = sessions
    ds = ResearchDataset(universe, annotate_calendar(sessions), prices, bench, quality,
                         build_sector_peer_groups(universe, available=set(keep)),
                         include_sr=False)
    return prepare_inputs(ds)


@pytest.fixture
def guard(tmp_path):
    hyp = tmp_path / "h.yaml"
    shutil.copy(HYPOTHESES_FILE, hyp)
    write_lock(hyp, tmp_path / "h.lock")
    return TestWindowGuard(hyp, tmp_path / "h.lock", tmp_path / "access.jsonl",
                           test_window=(date(2025, 1, 1), date(2025, 6, 30)))


@pytest.mark.parametrize("family,keys", [
    ("F1", {"main", "false_positives", "by_peer_tier"}),
    ("F2", {"main", "excluding_half_days_and_post_holiday"}),
    ("F3", {"main", "band_summary", "single_vs_combined", "regime_breakdown"}),
])
def test_family_tables(inputs, family, keys):
    tables = family_tables(inputs, family, ("2023-01-01", "2023-12-31"), n_boot=100)
    assert keys <= set(tables)
    assert "q_value" in tables["main"].columns


def test_test_window_opened_once(inputs, guard):
    res = run_family(inputs, "F2", guard, open_test=True, n_boot=100)
    assert {"train", "validation", "test"} <= set(res)
    assert res["test"]["access"].iloc[0]["status"] == "locked"
    with pytest.raises(TestWindowAlreadyOpened):
        run_family(inputs, "F2", guard, open_test=True, n_boot=100)


def test_without_opening_no_test_results(inputs, guard):
    res = run_family(inputs, "F1", guard, open_test=False, n_boot=100)
    assert "test" not in res and guard.accesses() == []


def test_report_written(inputs, guard, tmp_path):
    res = run_family(inputs, "F2", guard, open_test=True, n_boot=100)
    path = write_family_report("F2", res, tmp_path / "s2.md", notes="note")
    text = path.read_text()
    assert "Halit Dündar" in text and "Out-of-sample stability" in text
    assert "Test window access record" in text


def test_robustness_is_logged_post_hoc(inputs, guard, tmp_path):
    from bist_harness.research.runner import append_robustness_section, run_robustness

    run_family(inputs, "F3", guard, open_test=True, n_boot=50)
    res = run_robustness(inputs, "F3", guard, "nominal drift", n_boot=50)
    access = res["test"]["access"].iloc[0]
    assert access["status"] == "post-hoc" and access["repeat"]
    assert "abn" not in res["train"]["main_adjusted"].columns[0]
    path = tmp_path / "s3.md"
    path.write_text("# x\n")
    append_robustness_section("F3", res, path, "nominal drift")
    assert "not pre-registered" in path.read_text()
