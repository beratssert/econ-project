"""Citation and numeric-claim verifier for LLM explanations.

Every number in an explanation must be traceable to the committed evidence:
- normalization: Turkish/English decimal and thousands separators, %, percentage points (pp,
  puan), basis points (bp, baz puan), multiples (x);
- tolerance: half a unit of the displayed precision (8.46 may be written 8.5) or 1% relative;
- unit equivalence: a percent figure may match an evidence fraction (8.5% <-> 0.085);
- derived numbers: differences and ratios of two evidence numbers, and k/n ratios written as
  '11/17' (the implied 64.7% is also accepted);
- ignored tokens: dates, years, fiscal periods, evidence IDs and indicator parameters such as
  RSI(14).
Explanations must cite at least one evidence ID and may not cite unknown IDs.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field

REL_TOL = 0.01

NUMBER_RE = re.compile(
    r"(?<![\w.,/])(?P<sign>[-−+])?(?P<num>\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:,\d{3})+\.\d+|"
    r"\d+(?:[.,]\d+)?)"
    r"(?P<unit>\s*(?:%|percent|per cent|percentage points?|pp|puan|bp|basis points?|"
    r"baz puan|x|times))?(?![\w/])",
    re.IGNORECASE,
)
YUZDE_RE = re.compile(r"yüzde\s+(?P<num>\d+(?:[.,]\d+)?)", re.IGNORECASE)
RATIO_RE = re.compile(r"(?<![\w.])(?P<k>\d+)\s*/\s*(?P<n>\d+)(?![\w.])")
EVIDENCE_ID_RE = re.compile(r"\bE(\d+)\b")
ADVICE_RE = re.compile(
    r"\b(will (?:rise|fall|increase|decrease|go up|go down|outperform|reach)|guarantee[ds]?|"
    r"certainly|target price|price target|you should|we recommend|recommend(?:ed)? (?:buying|"
    r"selling)|(?:strong )?buy now|sell now|investment advice:)\b",
    re.IGNORECASE,
)
DISCLAIMER_RE = re.compile(r"no guarantee of future return", re.IGNORECASE)
SKIP_RES = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{4}\b"),
    re.compile(r"\b(?:19|20)\d{2}\s*Q[1-4]\b", re.IGNORECASE),
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(r"\bE\d+\b"),
    re.compile(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b"),  # tickers / names like XU100, BIST100
    re.compile(r"\b(?:RSI|ATR|SMA|EMA|KAMA|MACD|Bollinger|Supertrend|Ichimoku)\s*\([\d.,\s]+\)",
               re.IGNORECASE),
    re.compile(r"\bBIST\s*100\b", re.IGNORECASE),
    # indicator windows ("200 günlük SMA", "200-day", "SMA 200") are labels, not claims
    re.compile(r"\b\d+\s*(?:günl[üu][kğ]\w*|-day|day)\b", re.IGNORECASE),
    re.compile(r"\b(?:SMA|EMA)\s+(?:5|10|20|50|100|200)\b(?![.,]\d)", re.IGNORECASE),
]


@dataclass
class NumberMention:
    raw: str
    value: float
    unit: str  # 'percent' | 'pp' | 'bp' | 'x' | 'plain'
    decimals: int
    start: int


@dataclass
class VerificationResult:
    numbers: list[NumberMention]
    unsupported: list[NumberMention]
    cited_ids: set[str]
    unknown_ids: set[str]
    valid: bool
    reasons: list[str] = field(default_factory=list)


def parse_number(text: str, decimal_comma: bool = False) -> tuple[float, int]:
    """Parse '1.234,5', '1,234.5', '8,5', '8.5', '1,234' -> (value, displayed decimals).

    With `decimal_comma` (Turkish text) a single comma is always the decimal mark, so '0,092'
    is 0.092 and '1,234' is 1.234; '1.234' is then read as a thousands-separated 1234.
    """
    t = text
    if decimal_comma and "," in t and "." not in t:
        t = t.replace(",", ".")
    elif decimal_comma and re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
        t = t.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+,\d+", t):
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+\.\d+", t):
        t = t.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+", t):
        t = t.replace(",", "")
    elif "," in t:
        t = t.replace(",", ".")
    decimals = len(t.split(".")[1]) if "." in t else 0
    return float(t), decimals


def _unit(raw_unit: str | None) -> str:
    u = (raw_unit or "").strip().lower()
    if u in ("%", "percent", "per cent"):
        return "percent"
    if u.startswith("percentage point") or u in ("pp", "puan"):
        return "pp"
    if u in ("bp", "baz puan") or u.startswith("basis point"):
        return "bp"
    if u in ("x", "times"):
        return "x"
    return "plain"


def _masked(text: str) -> str:
    masked = text
    for rx in SKIP_RES:
        masked = rx.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def extract_numbers(text: str, decimal_comma: bool = False
                    ) -> tuple[list[NumberMention], list[tuple[int, int]]]:
    """Numbers (with units) and k/n ratios found outside ignored tokens."""
    masked = _masked(text)
    ratios = []
    for m in RATIO_RE.finditer(masked):
        ratios.append((int(m.group("k")), int(m.group("n"))))
        masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
    mentions = []
    for m in YUZDE_RE.finditer(masked):
        value, dec = parse_number(m.group("num"), decimal_comma)
        mentions.append(NumberMention(m.group(0), value, "percent", dec, m.start()))
        masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
    for m in NUMBER_RE.finditer(masked):
        value, dec = parse_number(m.group("num"), decimal_comma)
        if m.group("sign") in ("-", "−"):
            value = -value
        mentions.append(NumberMention(m.group(0).strip(), value, _unit(m.group("unit")), dec,
                                      m.start()))
    return sorted(mentions, key=lambda x: x.start), ratios


def candidate_values(evidence_numbers: list[float], unit: str = "plain",
                     signed: bool = False, derived: bool = True) -> set[float]:
    """Values a number with `unit` may legitimately take, derived from the evidence.

    percent: evidence values, fractions x100, and 100*k/n for integer counts
    pp / bp / plain: evidence values, fractions x100, and differences of two values
    x: evidence values and ratios of two positive values
    Unsigned mentions may also match absolute values ("fell 2.5%" for -0.025).
    """
    base = [float(v) for v in evidence_numbers if v is not None and math.isfinite(v)]
    cands = set(base)
    cands.update(v * 100 for v in base if abs(v) <= 1.5 and v != int(v))
    if not derived:
        pass
    elif unit == "percent":
        ints = [v for v in base if v == int(v) and v > 0]
        cands.update(100 * a / b for a, b in itertools.permutations(ints, 2) if a < b)
    elif unit in ("pp", "bp", "plain"):
        cands.update(a - b for a, b in itertools.permutations(base, 2))
    elif unit == "x":
        pos = [v for v in base if v > 0]
        cands.update(a / b for a, b in itertools.permutations(pos, 2))
    if not signed:
        cands.update(abs(v) for v in list(cands))
    return cands


def _close(x: float, y: float, decimals: int, rel_tol: float = REL_TOL) -> bool:
    half_unit = 0.5 * 10 ** (-decimals)
    return abs(x - y) <= half_unit + 1e-9 or (
        y != 0 and abs(x - y) / abs(y) <= rel_tol)


def supported(mention: NumberMention, evidence_numbers: list[float],
              derived: bool = True, rel_tol: float = REL_TOL) -> bool:
    signed = mention.value < 0 or mention.raw.lstrip().startswith(("+", "-", "−"))
    unit = "pp" if mention.unit == "bp" else mention.unit
    value = mention.value / 100 if mention.unit == "bp" else mention.value
    decimals = mention.decimals + (2 if mention.unit == "bp" else 0)
    return any(_close(value, c, decimals, rel_tol)
               for c in candidate_values(evidence_numbers, unit, signed, derived))


def verify_explanation(
    text: str,
    evidence_numbers: list[float],
    evidence_ids: set[str],
    require_citation: bool = True,
    allowed_numbers: list[float] | None = None,
    decimal_comma: bool = False,
) -> VerificationResult:
    mentions, ratios = extract_numbers(text, decimal_comma)
    numbers = list(evidence_numbers) + list(allowed_numbers or [])
    unsupported = [m for m in mentions if not supported(m, numbers)]
    base = set(float(v) for v in numbers)
    for k, n in ratios:
        if not (k in base and n in base):
            unsupported.append(NumberMention(f"{k}/{n}", k / n if n else math.nan, "ratio", 0,
                                             -1))
    advice = [m.group(0) for m in ADVICE_RE.finditer(DISCLAIMER_RE.sub("", text))]
    cited = {f"E{m}" for m in EVIDENCE_ID_RE.findall(text)}
    unknown = cited - set(evidence_ids)
    reasons = []
    if unsupported:
        reasons.append("unsupported numbers: " + ", ".join(m.raw for m in unsupported))
    if unknown:
        reasons.append("unknown evidence ids: " + ", ".join(sorted(unknown)))
    if require_citation and not cited:
        reasons.append("no evidence cited")
    if advice:
        reasons.append("forward-looking or advice language: " + ", ".join(advice))
    return VerificationResult(mentions, unsupported, cited, unknown, not reasons, reasons)
