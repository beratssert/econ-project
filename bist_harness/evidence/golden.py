"""Deterministic golden set for the numeric verifier.

Each case pairs an evidence set with an explanation and a label (faithful or hallucinated).
Faithful explanations vary the presentation (rounding, Turkish decimal comma, percent vs
fraction, percentage points, derived gaps, k/n ratios). Hallucinated explanations are mostly
near-misses (slightly wrong value, unit error, sign error, wrong denominator, wrong window);
a minority are blatant fabrications.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    evidence_numbers: tuple[float, ...]
    text: str
    faithful: bool
    kind: str


def _fmt(x: float, dec: int, comma: bool = False) -> str:
    s = f"{x:.{dec}f}"
    return s.replace(".", ",") if comma else s


def _evidence(rng: random.Random) -> dict:
    lag = round(rng.uniform(2.0, 15.0), 2)  # pp behind peers
    peer = round(rng.uniform(3.0, 20.0), 2)  # peer median return %
    window = rng.choice([5, 10, 20, 60])
    n = rng.randint(18, 60)
    k = rng.randint(n // 3, n - 2)
    rev = round(rng.uniform(-0.2, 0.6), 4)  # fraction
    nd = round(rng.uniform(-1.5, 1.5), 2)  # x change
    return {"lag": lag, "peer": peer, "window": window, "k": k, "n": n, "rev": rev, "nd": nd}


def _numbers(e: dict) -> tuple[float, ...]:
    return (e["lag"], e["peer"], e["window"], e["k"], e["n"], e["rev"], e["nd"])


def faithful_text(e: dict, variant: int) -> tuple[str, str]:
    comma = variant % 2 == 1
    if variant % 7 == 0:
        return (f"E1: the stock trails peers by {_fmt(e['lag'], 1, comma)} percentage points "
                f"over {e['window']} days.", "rounded_pp")
    if variant % 7 == 1:
        return (f"E2 shows the peer median gained {_fmt(e['peer'], 1, comma)}% "
                f"in {e['window']} sessions.", "percent")
    if variant % 7 == 2:
        return (f"Lower-band reversals worked in {e['k']}/{e['n']} cases (E3), a hit rate of "
                f"{_fmt(100 * e['k'] / e['n'], 1, comma)}%.", "ratio")
    if variant % 7 == 3:
        return (f"Revenue grew {_fmt(100 * e['rev'], 1, comma)}% year to date (E4).",
                "fraction_to_percent")
    if variant % 7 == 4:
        return (f"The gap between peer return and the stock lag is "
                f"{_fmt(e['peer'] - e['lag'], 1, comma)} points (E1, E2).", "derived_diff")
    if variant % 7 == 5:
        return (f"Net Debt/EBITDA changed by {_fmt(e['nd'], 2, comma)}x (E5), "
                f"RSI(14) context aside.", "multiple")
    return (f"According to E1 the lag is {_fmt(e['lag'], 2, comma)} pp as of 2026-10-16 "
            f"for 2026Q2.", "exact_with_dates")


def hallucinated_text(e: dict, variant: int, rng: random.Random) -> tuple[str, str]:
    v = variant % 10
    if v in (0, 1):  # near-miss value
        wrong = e["lag"] + rng.choice([-1, 1]) * rng.uniform(0.3, 0.9)
        return (f"E1: the stock trails peers by {_fmt(wrong, 1)} percentage points.",
                "near_miss_value")
    if v == 2:  # unit error: fraction printed as percent without scaling
        return (f"Revenue grew {_fmt(e['rev'] * 1000, 1)}% year to date (E4).", "unit_error")
    if v == 3:  # sign error
        if abs(e["nd"]) < 0.05:
            e = {**e, "nd": 0.75}
        return (f"Net Debt/EBITDA changed by {_fmt(-e['nd'] * 1.5, 2)}x (E5).", "sign_error")
    if v == 4:  # wrong denominator
        return (f"Reversals worked in {e['k']}/{e['n'] + rng.randint(2, 5)} cases (E3).",
                "wrong_denominator")
    if v == 5:  # wrong window
        wrong = {5: 15, 10: 30, 20: 40, 60: 90}[e["window"]]
        return (f"E2 shows the peer median gained {_fmt(e['peer'], 1)}% over {wrong} days.",
                "wrong_window")
    if v == 6:  # near-miss percent
        wrong = e["peer"] * rng.choice([0.9, 1.1]) + rng.choice([-0.4, 0.4])
        return (f"E2 shows the peer median gained {_fmt(wrong, 1)}%.", "near_miss_percent")
    if v == 7:  # near-miss hit rate
        wrong = 100 * e["k"] / e["n"] + rng.choice([-1, 1]) * rng.uniform(3.0, 6.0)
        return (f"Lower-band reversals had a hit rate of {_fmt(wrong, 1)}% (E3).",
                "near_miss_rate")
    # blatant fabrications
    return (f"E1 implies an expected return of {rng.randint(25, 95)}% within "
            f"{rng.randint(2, 4)} weeks.", "blatant")


def golden_set(n_faithful: int = 100, n_hallucinated: int = 100, seed: int = 481
               ) -> list[GoldenCase]:
    rng = random.Random(seed)
    cases = []
    for i in range(n_faithful):
        e = _evidence(rng)
        text, kind = faithful_text(e, i)
        cases.append(GoldenCase(f"F{i:03d}", _numbers(e), text, True, kind))
    for i in range(n_hallucinated):
        e = _evidence(rng)
        text, kind = hallucinated_text(e, i, rng)
        cases.append(GoldenCase(f"H{i:03d}", _numbers(e), text, False, kind))
    return cases
