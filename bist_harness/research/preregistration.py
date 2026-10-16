"""Hypothesis pre-registration, lock file and one-time test-window access guard."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import yaml

from bist_harness.settings import CONFIG_DIR, PROJECT_ROOT, TEST, TRAIN

HYPOTHESES_FILE = CONFIG_DIR / "hypotheses.yaml"
LOCK_FILE = CONFIG_DIR / "hypotheses.lock"
ACCESS_LOG = PROJECT_ROOT / "logs" / "test_window_access.jsonl"

FAMILIES = ("F1", "F2", "F3", "F4")
STATUSES = ("a_priori", "exploratory")
ALTERNATIVES = ("greater", "less", "two-sided")


class PreregistrationError(RuntimeError):
    pass


class TestWindowAlreadyOpened(PreregistrationError):
    __test__ = False  # not a pytest class


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_hypotheses(path: Path = HYPOTHESES_FILE) -> pd.DataFrame:
    """Load and validate pre-registered hypotheses."""
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    rows = doc.get("hypotheses", [])
    df = pd.DataFrame(rows)
    if df.empty:
        raise PreregistrationError("no hypotheses defined")
    if df["id"].duplicated().any():
        raise PreregistrationError(f"duplicate ids: {df.loc[df.id.duplicated(), 'id'].tolist()}")
    for h in rows:
        if h["family"] not in FAMILIES:
            raise PreregistrationError(f"{h['id']}: unknown family {h['family']}")
        if h["status"] not in STATUSES:
            raise PreregistrationError(f"{h['id']}: unknown status {h['status']}")
        if h["alternative"] not in ALTERNATIVES:
            raise PreregistrationError(f"{h['id']}: unknown alternative {h['alternative']}")
        if not h.get("horizons"):
            raise PreregistrationError(f"{h['id']}: horizons required")
        if h["status"] == "exploratory" and h.get("discovered_window") != "train":
            raise PreregistrationError(f"{h['id']}: exploratory hypotheses must come from train")
    df.attrs["fdr_alpha"] = doc.get("fdr_alpha", 0.10)
    return df


def write_lock(hypotheses: Path = HYPOTHESES_FILE, lock: Path = LOCK_FILE) -> dict:
    record = {
        "sha256": file_sha256(hypotheses),
        "locked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "file": Path(hypotheses).name,
    }
    Path(lock).write_text(json.dumps(record, indent=2) + "\n")
    return record


def assert_train_only(dates: pd.Index | pd.Series) -> None:
    """Raise if a hypothesis-discovery dataset contains dates outside TRAIN."""
    idx = pd.DatetimeIndex(dates)
    lo, hi = pd.Timestamp(TRAIN[0]), pd.Timestamp(TRAIN[1])
    if len(idx) and (idx.min() < lo or idx.max() > hi):
        raise PreregistrationError(
            f"discovery data spans {idx.min().date()}..{idx.max().date()}, outside train window"
        )


@dataclass(frozen=True)
class AccessRecord:
    family: str
    purpose: str
    status: str  # 'locked' or 'post-hoc'
    sha256: str
    opened_at: str
    repeat: bool


class TestWindowGuard:
    """Gatekeeper for the held-out test window.

    Each hypothesis family may open the test window once. Every access is appended to a JSONL
    log. If the hypotheses file no longer matches the lock, results are marked 'post-hoc'.
    """

    __test__ = False  # not a pytest class

    def __init__(
        self,
        hypotheses: Path = HYPOTHESES_FILE,
        lock: Path = LOCK_FILE,
        access_log: Path = ACCESS_LOG,
        test_window: tuple[date, date] = TEST,
    ):
        self.hypotheses = Path(hypotheses)
        self.lock = Path(lock)
        self.access_log = Path(access_log)
        self.test_window = test_window

    def status(self) -> str:
        if not self.lock.exists():
            raise PreregistrationError("hypotheses.lock missing; pre-register before testing")
        locked = json.loads(self.lock.read_text())["sha256"]
        return "locked" if locked == file_sha256(self.hypotheses) else "post-hoc"

    def accesses(self, family: str | None = None) -> list[dict]:
        if not self.access_log.exists():
            return []
        records = [json.loads(line) for line in self.access_log.read_text().splitlines() if line]
        return [r for r in records if family is None or r["family"] == family]

    def open(self, family: str, purpose: str, repeat_reason: str | None = None) -> AccessRecord:
        if family not in FAMILIES:
            raise PreregistrationError(f"unknown family {family}")
        status = self.status()
        previous = self.accesses(family)
        if previous and not repeat_reason:
            raise TestWindowAlreadyOpened(
                f"test window already opened for {family} at {previous[0]['opened_at']}"
            )
        record = AccessRecord(
            family=family,
            purpose=purpose if not repeat_reason else f"{purpose} [repeat: {repeat_reason}]",
            status="post-hoc" if previous else status,
            sha256=file_sha256(self.hypotheses),
            opened_at=datetime.now(UTC).isoformat(timespec="seconds"),
            repeat=bool(previous),
        )
        self.access_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.access_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.__dict__) + "\n")
        return record

    def slice_test(self, frame: pd.DataFrame, record: AccessRecord) -> pd.DataFrame:
        """Return the test-window rows of a date-indexed frame; requires an access record."""
        if not isinstance(record, AccessRecord):
            raise PreregistrationError("open the test window through TestWindowGuard.open first")
        lo, hi = (pd.Timestamp(d) for d in self.test_window)
        return frame.loc[(frame.index >= lo) & (frame.index <= hi)]
