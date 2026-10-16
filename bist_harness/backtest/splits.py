"""Train / validation / test windows and rolling walk-forward splits."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from bist_harness.settings import TEST, TRAIN, VALIDATION


@dataclass(frozen=True)
class Split:
    name: str
    train: tuple[pd.Timestamp, pd.Timestamp]
    test: tuple[pd.Timestamp, pd.Timestamp]


def standard_windows() -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    return {name: (pd.Timestamp(a), pd.Timestamp(b))
            for name, (a, b) in (("train", TRAIN), ("validation", VALIDATION), ("test", TEST))}


def label_period(dates: pd.DatetimeIndex) -> pd.Series:
    out = pd.Series("outside", index=dates, dtype=object)
    for name, (a, b) in standard_windows().items():
        out[(dates >= a) & (dates <= b)] = name
    return out


def walk_forward(
    sessions: pd.DatetimeIndex,
    train_months: int = 24,
    test_months: int = 6,
    step_months: int = 6,
    end: pd.Timestamp | None = None,
) -> list[Split]:
    """Rolling splits: train on the previous `train_months`, test on the next `test_months`.

    Test windows never overlap their training windows and never extend past `end`.
    """
    sessions = pd.DatetimeIndex(sessions)
    end = pd.Timestamp(end) if end is not None else sessions.max()
    splits = []
    start = sessions.min()
    k = 0
    while True:
        train_start = start + pd.DateOffset(months=k * step_months)
        train_end = train_start + pd.DateOffset(months=train_months) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = min(test_start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1),
                       end)
        if test_start > end:
            break
        splits.append(Split(f"wf{k + 1:02d}", (train_start, train_end), (test_start, test_end)))
        k += 1
    return splits
