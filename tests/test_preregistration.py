import shutil
from datetime import date

import pandas as pd
import pytest

from bist_harness.research.preregistration import (
    HYPOTHESES_FILE,
    LOCK_FILE,
    PreregistrationError,
    TestWindowAlreadyOpened,
    TestWindowGuard,
    assert_train_only,
    file_sha256,
    load_hypotheses,
    write_lock,
)


@pytest.fixture
def guard(tmp_path):
    hyp = tmp_path / "hypotheses.yaml"
    shutil.copy(HYPOTHESES_FILE, hyp)
    lock = tmp_path / "hypotheses.lock"
    write_lock(hyp, lock)
    return TestWindowGuard(hyp, lock, tmp_path / "access.jsonl",
                           test_window=(date(2025, 1, 1), date(2026, 10, 16)))


def test_committed_hypotheses_valid_and_cover_all_families():
    df = load_hypotheses()
    assert set(df["family"]) == {"F1", "F2", "F3", "F4"}
    assert (df["status"] == "a_priori").all()
    assert df.attrs["fdr_alpha"] == 0.10


def test_committed_lock_matches_hypotheses():
    import json

    assert json.loads(LOCK_FILE.read_text())["sha256"] == file_sha256(HYPOTHESES_FILE)


def test_exploratory_requires_train_discovery(tmp_path):
    bad = tmp_path / "h.yaml"
    bad.write_text(
        "hypotheses:\n  - {id: X, family: F2, status: exploratory, alternative: greater,"
        " horizons: [1], discovered_window: test}\n"
    )
    with pytest.raises(PreregistrationError, match="train"):
        load_hypotheses(bad)


def test_duplicate_ids_rejected(tmp_path):
    bad = tmp_path / "h.yaml"
    row = "{id: X, family: F2, status: a_priori, alternative: greater, horizons: [1]}"
    bad.write_text(f"hypotheses:\n  - {row}\n  - {row}\n")
    with pytest.raises(PreregistrationError, match="duplicate"):
        load_hypotheses(bad)


def test_guard_opens_once_per_family(guard):
    rec = guard.open("F2", "calendar test evaluation")
    assert rec.status == "locked" and not rec.repeat
    with pytest.raises(TestWindowAlreadyOpened):
        guard.open("F2", "again")
    guard.open("F3", "reversal test evaluation")
    assert len(guard.accesses()) == 2
    assert len(guard.accesses("F2")) == 1


def test_repeat_access_is_logged_as_post_hoc(guard):
    guard.open("F1", "first")
    rec = guard.open("F1", "second", repeat_reason="bug fix in lag score")
    assert rec.repeat and rec.status == "post-hoc"
    assert len(guard.accesses("F1")) == 2


def test_modified_hypotheses_mark_post_hoc(guard):
    with open(guard.hypotheses, "a") as fh:
        fh.write("\n# edited after lock\n")
    assert guard.status() == "post-hoc"
    assert guard.open("F4", "late").status == "post-hoc"


def test_missing_lock_blocks_access(tmp_path):
    g = TestWindowGuard(HYPOTHESES_FILE, tmp_path / "nolock", tmp_path / "log.jsonl")
    with pytest.raises(PreregistrationError, match="lock"):
        g.open("F1", "x")


def test_slice_test_requires_access_record(guard):
    idx = pd.date_range("2024-12-30", "2025-01-03", freq="D")
    frame = pd.DataFrame({"x": range(len(idx))}, index=idx)
    with pytest.raises(PreregistrationError):
        guard.slice_test(frame, None)
    rec = guard.open("F3", "slice")
    out = guard.slice_test(frame, rec)
    assert out.index.min() == pd.Timestamp("2025-01-01")


def test_assert_train_only():
    assert_train_only(pd.date_range("2020-01-02", "2023-12-29", freq="B"))
    with pytest.raises(PreregistrationError):
        assert_train_only(pd.date_range("2023-12-01", "2024-01-05", freq="B"))
