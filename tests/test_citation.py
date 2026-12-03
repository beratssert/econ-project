import pytest

from bist_harness.evidence.citation import (
    extract_numbers,
    parse_number,
    verify_explanation,
)
from bist_harness.evidence.golden import golden_set
from bist_harness.research.stats import wilson_ci

IDS = {"E1", "E2", "E3", "E4", "E5"}


@pytest.mark.parametrize("raw,value,dec", [
    ("8,5", 8.5, 1), ("8.5", 8.5, 1), ("1.234,5", 1234.5, 1), ("1,234.5", 1234.5, 1),
    ("1,234", 1234.0, 0), ("12", 12.0, 0),
])
def test_parse_number(raw, value, dec):
    assert parse_number(raw) == (value, dec)


def test_extract_numbers_units_and_skips():
    text = ("E1 (2026-10-16, 2026Q2): XU100 fell 2,5% while the gap is 3.1 pp, RSI(14) is "
            "41.3 and spreads widened 25 bp; yüzde 46 faiz; 11/17 events; Net Debt/EBITDA 1.2x")
    mentions, ratios = extract_numbers(text)
    by_raw = {m.raw: m for m in mentions}
    assert by_raw["2,5%"].unit == "percent" and by_raw["2,5%"].value == 2.5
    assert by_raw["3.1 pp"].unit == "pp"
    assert by_raw["25 bp"].unit == "bp"
    assert by_raw["1.2x"].unit == "x"
    assert any(m.unit == "percent" and m.value == 46 for m in mentions)
    values = {m.value for m in mentions}
    assert not values & {2026.0, 16.0, 10.0, 14.0, 100.0, 1.0}
    assert ratios == [(11, 17)]


def test_rounding_unit_and_derived_tolerances():
    ev = [8.46, 0.085, 12.0, 3.5]
    assert verify_explanation("E1: 8.5 pp", ev, IDS).valid
    assert verify_explanation("E1: 8,5%", ev, IDS).valid  # 0.085 fraction or 8.46 rounded
    assert verify_explanation("E1: the gap is 8.5 points", [12.0, 3.5], IDS).valid
    assert verify_explanation("E1 and E2: gap 3.43x", [12.0, 3.5], IDS).valid  # ratio
    assert not verify_explanation("E1: 8.9 pp", ev, IDS).valid
    assert not verify_explanation("E1: -8.46", [8.46], IDS).valid


def test_ratio_needs_both_numbers():
    assert verify_explanation("E3: 11/17 (64.7%)", [11, 17], IDS).valid
    res = verify_explanation("E3: 11/18", [11, 17], IDS)
    assert not res.valid and "11/18" in res.reasons[0]


def test_citation_rules():
    assert not verify_explanation("The stock lags by 8.5 pp.", [8.5], IDS).valid
    res = verify_explanation("E9 says 8.5 pp.", [8.5], IDS)
    assert not res.valid and res.unknown_ids == {"E9"}
    assert verify_explanation("No numbers here, see E2.", [], IDS).valid


def test_bp_converts_to_pp():
    assert verify_explanation("E1: policy cut of 150 bp", [1.5], IDS).valid


def test_golden_set_composition():
    cases = golden_set()
    faithful = [c for c in cases if c.faithful]
    halluc = [c for c in cases if not c.faithful]
    assert len(faithful) >= 100 and len(halluc) >= 100
    near_miss = [c for c in halluc if c.kind != "blatant"]
    assert len(near_miss) / len(halluc) >= 0.7


def test_golden_set_error_rates():
    cases = golden_set()
    faithful = [c for c in cases if c.faithful]
    halluc = [c for c in cases if not c.faithful]
    false_rejects = [c for c in faithful
                     if not verify_explanation(c.text, list(c.evidence_numbers), IDS).valid]
    false_accepts = [c for c in halluc
                     if verify_explanation(c.text, list(c.evidence_numbers), IDS).valid]
    frr = len(false_rejects) / len(faithful)
    far = len(false_accepts) / len(halluc)
    frr_ci = wilson_ci(len(false_rejects), len(faithful))
    far_ci = wilson_ci(len(false_accepts), len(halluc))
    print(f"\nFRR={frr:.3f} CI={frr_ci} FAR={far:.3f} CI={far_ci}")
    print("false rejects:", [(c.case_id, c.kind, c.text) for c in false_rejects][:5])
    print("false accepts:", [(c.case_id, c.kind, c.text) for c in false_accepts][:5])
    assert frr <= 0.05
    # measured and reported; pp differences of two evidence values can coincide with a
    # near-miss, which is the known residual false-accept source
    assert far <= 0.15


def test_forward_looking_language_rejected():
    res = verify_explanation("The stock will rise 8.5% [E1].", [8.5], IDS)
    assert not res.valid and "advice" in res.reasons[-1]
    assert not verify_explanation("Target price reached [E1].", [], IDS).valid
    ok = "Lag is 8.5 pp [E1]. Historical evidence only; no guarantee of future return."
    assert verify_explanation(ok, [8.5], IDS).valid


def test_decimal_comma_mode_reads_turkish_numbers():
    from bist_harness.evidence.citation import parse_number, verify_explanation

    assert parse_number("0,092", decimal_comma=True) == (0.092, 3)
    assert parse_number("1,234", decimal_comma=True) == (1.234, 3)
    assert parse_number("6.278", decimal_comma=True) == (6278.0, 0)
    assert parse_number("1.234,5", decimal_comma=True) == (1234.5, 1)
    assert parse_number("1,234") == (1234.0, 0)  # default (English) unchanged
    ok = verify_explanation("p = 0,092 [E1]", [0.092], {"E1"}, decimal_comma=True)
    assert ok.valid
    assert not verify_explanation("p = 0,092 [E1]", [0.092], {"E1"}).valid


def test_indicator_windows_are_not_claims():
    text = "50 günlük SMA 35,77, 200 günlük 29,86; SMA 200 üstünde; 200-day average [E1]"
    ok = verify_explanation(text, [35.7684, 29.8621], {"E1"}, decimal_comma=True)
    assert ok.valid, ok.reasons
    # a real number next to a window is still checked
    assert not verify_explanation("200 günlük ortalama 31,5 [E1]", [29.8621], {"E1"},
                                  decimal_comma=True).valid
    assert not verify_explanation("RSI 77,7 [E1]", [41.3], {"E1"}, decimal_comma=True).valid
