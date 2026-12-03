"""Question coverage: which parts of the question have no supporting tool output.

The answer verifier only checks that every number comes from a tool output; it cannot see that
a part of the question was never computed (a 20-day horizon when the tools returned 1-10 days,
an RSI threshold no tool applied, an abnormal return nobody calculated). This module reads the
question with fixed Turkish patterns, lists the parts it asks for, and checks each against the
tool outputs. Parts without evidence are reported in the answer by the harness ("kanıt yok"),
so an unanswered part is never silently skipped. It never adds numbers or claims of its own.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass

MONTHS = {"ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6,
          "temmuz": 7, "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12}
_MONTH_RX = "|".join(MONTHS)
RANGE_RE = re.compile(rf"\b({_MONTH_RX})\s*(?:[–—-]|ile)\s*({_MONTH_RX})\s+(\d{{4}})")
MONTH_RE = re.compile(rf"\b({_MONTH_RX})\s+(\d{{4}})")
EVENT_WORDS = re.compile(r"olay|dokun|düştü|çıktı|sinyal|kırıl|geçti")
HORIZON_RE = re.compile(
    r"(?:sonraki|izleyen|takip eden)\s+(\d{1,3})\s*(?:işlem\s+gün|iş\s+gün|seans|gün)"
    r"|(\d{1,3})\s*(?:işlem\s+gün\w*|iş\s+gün\w*|seans|gün)\s+(?:sonra|içinde)")
RSI_RE = re.compile(
    r"rsi(?:\s*\(\s*\d+\s*\))?[^.?!\d]{0,25}?(\d{2})\s*['’]?\w*\s+"
    r"(?:altı|altın|altında|üst|üzer|aş|geç)"
    r"|rsi(?:\s*\(\s*\d+\s*\))?\s*(?:[<>≤≥]=?)\s*(\d{2})")
BOUNDARY_KEYS = {"start", "end", "as_of", "data_cutoff", "first", "last", "date",
                 "available_at", "published_at", "split", "oos_start", "oos_end"}

KEYWORD_ITEMS = [
    # (key, label, question pattern, output-key pattern, tools allowed to cover it or None)
    ("abnormal", "sektöre / endekse göre anormal getiri",
     r"anormal getiri|abnormal return", r"abnormal|excess|car_", None),
    ("duration", "hareketin süresi (gün)",
     r"\bsüre(?:si|sini|sı)?\b|kaç (?:işlem )?gün sürdü", r"duration", None),
    ("volume_ratio", "hacmin ortalamaya oranı",
     r"hacm\w*[^.?!]{0,40}ortalama\w*[^.?!]{0,15}oran|hacim oranı",
     r"volume_ratio|vol_ratio|rel_volume", None),
    ("drawdown", "maksimum düşüş",
     r"maksimum düşüş|en büyük düşüş|max(?:imum)? drawdown|maksimum kayıp",
     r"max_drawdown|mdd", {"get_stock_history", "get_index_history"}),
    ("peak", "zirve tarihi", r"zirve|tepe (?:tarihi|noktası)", r"peak_date|high_date|max_date",
     None),
    ("trough", "dip tarihi", r"dip (?:tarihi|noktası)|en düşük (?:seviye|nokta|kapanış)",
     r"trough_date|low_date|min_date", None),
    ("total_return", "dönem toplam getirisi", r"toplam getiri|kümülatif getiri",
     r"total_return|range_return|period_return|buy_and_hold_return",
     {"get_stock_history", "get_index_history",
                                                   "rank_sector_relative_strength"}),
]


@dataclass
class Requirement:
    key: str
    label: str
    covered: bool


@dataclass
class Item:
    tool: str
    arguments: dict
    output: dict


def _walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path + (str(k),), v
            yield from _walk(v, path + (str(k),))
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                yield from _walk(v, path)
            else:
                yield path, v


def _keys(obj) -> set[str]:
    return {p[-1].lower() for p, _ in _walk(obj) if p}


def _text(item: Item) -> str:
    return json.dumps({"a": item.arguments, "o": item.output}, ensure_ascii=False,
                      default=str).lower()


def _has_horizon(items: Iterable[Item], h: int) -> bool:
    key_rx = re.compile(rf"(?:^|_){h}d$|^{h}$|^r_{h}$|^{h}g$|_{h}$")
    for it in items:
        for path, val in _walk({"a": it.arguments, "o": it.output}):
            if key_rx.search(path[-1].lower()):
                return True
            if "horizon" in path[-1].lower() and isinstance(val, list) and h in val:
                return True
            if path[-1] == "hold_days" and val == h:  # holding period of a rule backtest
                return True
    return False


def _has_month(items: Iterable[Item], year: int, month: int) -> bool:
    prefix = f"{year:04d}-{month:02d}"
    for it in items:
        for path, val in _walk(it.output):
            if len(path) == 1 and path[0].lower() in BOUNDARY_KEYS:
                continue  # the queried window itself, not an event inside it
            if isinstance(val, str) and val.startswith(prefix):
                return True
            if path and path[-1].startswith(prefix):
                return True
    return False


def requirements(question: str, items: list[Item],
                 known_tickers: Iterable[str] = ()) -> list[Requirement]:
    q = question.lower()
    out: list[Requirement] = []
    for m in HORIZON_RE.finditer(q):
        h = int(m.group(1) or m.group(2))
        if not any(r.key == f"horizon_{h}" for r in out):
            out.append(Requirement(f"horizon_{h}", f"{h} işlem günü sonrası sonuç",
                                   _has_horizon(items, h)))
    for m in RSI_RE.finditer(q):
        v = m.group(1) or m.group(2)
        rx = re.compile(rf"rsi[a-z_]*\"?\s*[:<>=]*\s*\"?(?:[a-z_]*_)?{v}\b")
        out.append(Requirement(f"rsi_{v}", f"RSI {v} eşiği koşulu",
                               any(rx.search(_text(it)) for it in items)))
    if EVENT_WORDS.search(q):
        from bist_harness.qa.augment import FROM_TO_RE
        from bist_harness.qa.augment import RANGE_RE as DATE_RANGE_RE

        masked = DATE_RANGE_RE.sub(" ", FROM_TO_RE.sub(" ", RANGE_RE.sub(" ", q)))
        for m in MONTH_RE.finditer(masked):
            name, year = m.group(1), int(m.group(2))
            key = f"month_{year}_{MONTHS[name]}"
            if not any(r.key == key for r in out):
                out.append(Requirement(key, f"{name.capitalize()} {year} olayının ayrı sonucu",
                                       _has_month(items, year, MONTHS[name])))
    for key, label, q_rx, k_rx, tools in KEYWORD_ITEMS:
        if re.search(q_rx, q):
            rx = re.compile(k_rx)
            ok = any(any(rx.search(k) for k in _keys(it.output))
                     for it in items if tools is None or it.tool in tools
                     or it.output.get("strategy") == "rule")  # rule backtest metrics
            out.append(Requirement(key, label, ok))
    texts = [_text(it) for it in items]
    for t in known_tickers:
        if re.search(rf"\b{re.escape(t.lower())}\b", q):
            out.append(Requirement(f"ticker_{t}", f"{t} verisi",
                                   any(re.search(rf"\b{t.lower()}\b", x) for x in texts)))
    if re.search(r"\bxu100\b|bist ?100|\bendeks", q):
        out.append(Requirement("index", "XU100 (endeks) karşılaştırması",
                               any(it.tool == "get_index_history" or "xu100" in x
                                   for it, x in zip(items, texts, strict=True))))
    return out


def missing_note(reqs: list[Requirement]) -> str | None:
    miss = [r.label for r in reqs if not r.covered]
    if not miss:
        return None
    return ("[Kapsam kontrolü — harness] Soruda istenen şu kısımlar için araç çıktısı yok; "
            "bu kısımlar yanıtlanmadı (kanıt yok): " + "; ".join(miss) + ".")
