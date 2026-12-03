"""Harness-added tool calls for question types the fine-tuned planner was not trained on.

The adapter was trained on a fixed tool catalogue; the newer tool modes (period statistics,
condition scans, rule backtests, Bollinger squeeze, RSI divergence, pre-disclosure momentum)
are not in it. Changing the planner prompt would change the input the model was trained on,
so instead the harness reads the question with fixed Turkish patterns and adds the matching
calls itself. They are recorded with source "harness" (like the quality checks the harness
adds), so the trace shows which evidence came from the model's plan and which from these rules.
A question that matches none of the patterns gets no extra call: its path is unchanged.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date

from bist_harness.qa.coverage import MONTHS

_M = "|".join(MONTHS)
_FULL = r"\d{1,2}\.\d{1,2}\.\d{4}"
_MON = rf"(?:{_M})\s+\d{{4}}"
_DAYMON = rf"\d{{1,2}}\s+(?:{_M})\s+\d{{4}}"
_DATE = rf"(?:{_FULL}|{_DAYMON}|{_MON})"
DASH = r"\s*(?:[–—-]|ile)\s*"
RANGE_RE = re.compile(rf"({_DATE}){DASH}({_DATE})")
MONTH_PAIR_RE = re.compile(rf"\b({_M}){DASH}({_M})\s+(\d{{4}})")
FROM_TO_RE = re.compile(rf"({_DATE})\s+\w+\s+({_FULL}|{_DAYMON})\S*\s+kadar")
MONTH_RE = re.compile(rf"\b({_M})\s+(\d{{4}})")
QUARTER_RE = re.compile(r"(\d{4})\s*(?:yılı\s*)?([1-4])\.\s*çeyre|(\d{4})\s*q([1-4])")

RSI = r"rsi(?:\s*\(\s*\d+\s*\))?"
RSI_CMP_RE = re.compile(rf"{RSI}\s*(<=|>=|≤|≥|<|>)\s*(\d{{1,2}})")
RSI_WORD_RE = re.compile(
    rf"{RSI}[^.?!;\d]{{0,30}}?(\d{{1,2}})\s*['’]?\w*\s+"
    r"(?P<what>(?:indiği|indi)\s+ya da altına|altına|altında|üzerine|üstüne|üzerinde|üstünde)"
    r"\s*(?P<verb>\w*)")
HORIZON_RE = re.compile(r"((?:\d{1,2}\s*(?:,|ve)\s*)*\d{1,2})\s*(?:işlem\s+gün|iş\s+gün|seans)")
RULE_RE = re.compile(r"kural\w*[^:]*:\s*(?P<entry>.+?)\s(?:ertesi gün açılışta\s+)?al\b[;,.]?"
                     r"\s*(?P<exit>.+?)\s(?:ertesi gün açılışta\s+)?sat\b")
HOLD_RE = re.compile(r"(\d{1,3})\s*(?:işlem\s+)?gün\w*\s+sonra\s+sat")
STATS_RE = re.compile(r"toplam getiri|maksimum düşüş|drawdown|zirve|yükseliş oranı|"
                      r"yükselişini|dibinden|sırala|anormal getiri")
SQUEEZE_RE = re.compile(r"daralma|squeeze|bant genişliğ")
DIVERGENCE_RE = re.compile(r"uyumsuzlu[kğ]|divergence")
EARNINGS_RE = re.compile(r"bilanço\w*[^.?!]{0,60}açıklan")


@dataclass
class Augment:
    calls: list[tuple[str, dict]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _day(tok: str, end: bool, cap: date) -> date:
    tok = tok.strip()
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", tok)
    dm = re.fullmatch(r"(\d{1,2})\s+(\S+)\s+(\d{4})", tok)
    if m:
        d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    elif dm:
        d = date(int(dm.group(3)), MONTHS[dm.group(2)], int(dm.group(1)))
    else:
        name, year = tok.split()
        mo, yr = MONTHS[name], int(year)
        d = date(yr, mo, calendar.monthrange(yr, mo)[1] if end else 1)
    return min(d, cap)


def date_ranges(q: str, cap: date) -> list[tuple[date, date]]:
    """Explicit periods in order of appearance (lower-cased question)."""
    found = []
    for m in MONTH_PAIR_RE.finditer(q):
        yr = int(m.group(3))
        found.append((m.start(), _day(f"{m.group(1)} {yr}", False, cap),
                      _day(f"{m.group(2)} {yr}", True, cap)))
    masked = MONTH_PAIR_RE.sub(lambda m: " " * len(m.group(0)), q)
    for rx in (RANGE_RE, FROM_TO_RE):
        for m in rx.finditer(masked):
            found.append((m.start(), _day(m.group(1), False, cap), _day(m.group(2), True, cap)))
        masked = rx.sub(lambda m: " " * len(m.group(0)), masked)
    return [(a, b) for _, a, b in sorted(found) if a <= b]


def event_months(q: str, cap: date) -> list[tuple[str, date, date]]:
    """Single months named as event dates (not part of a range)."""
    masked = MONTH_PAIR_RE.sub(" ", q)
    masked = RANGE_RE.sub(" ", masked)
    masked = FROM_TO_RE.sub(" ", masked)
    return [(f"{m.group(1).capitalize()} {m.group(2)}", _day(m.group(0), False, cap),
             _day(m.group(0), True, cap)) for m in MONTH_RE.finditer(masked)]


def horizons(q: str, default=(5, 10, 20)) -> list[int]:
    hz: list[int] = []
    for m in HORIZON_RE.finditer(q):
        tail = q[m.end():m.end() + 25]
        if re.match(r"\w*\s+(?:dönem|önce)", tail):
            continue
        for n in re.findall(r"\d{1,2}", m.group(1)):
            if 1 <= int(n) <= 60 and int(n) not in hz:
                hz.append(int(n))
    return sorted(hz) or list(default)


def rsi_rules(text: str, crossing: bool) -> list[str]:
    rules = []
    for m in RSI_CMP_RE.finditer(text):
        op = {"<": "below", "<=": "le", "≤": "le", ">": "above", ">=": "ge", "≥": "ge"}[m.group(1)]
        rules.append(f"rsi_{op}_{m.group(2)}")
    for m in RSI_WORD_RE.finditer(text):
        v, what, verb = m.group(1), m.group("what"), m.group("verb")
        if "ya da" in what:
            rules.append(f"rsi_le_{v}")
            continue
        up = what.startswith(("üzer", "üst"))
        cross = crossing and re.match(r"(?:çık|geç|kes)", verb or "")
        op = ("cross_above" if up else "cross_below") if cross else ("above" if up else "below")
        rules.append(f"rsi_{op}_{v}")
    return list(dict.fromkeys(rules))


def band_rules(text: str) -> list[str]:
    rules = []
    if re.search(r"alt\s+(?:bollinger\s+)?band\w*\s+dokun\w*\s+veya\s+altında", text) or \
            re.search(r"alt\s+(?:bollinger\s+)?band\w*\s+dokun", text):
        rules.append("low_below_bb_lower")
    elif re.search(r"(?:kapanış\s+)?alt\s+(?:bollinger\s+)?band\w*\s+altında", text):
        rules.append("close_below_bb_lower")
    if re.search(r"üst\s+(?:bollinger\s+)?band\w*\s+dokun", text):
        rules.append("high_above_bb_upper")
    if re.search(r"orta\s+(?:bollinger\s+)?band\w*[^,;.]{0,40}altına\s+in", text):
        rules.append("close_below_bb_mid")
    if re.search(r"orta\s+(?:bollinger\s+)?band\w*[^,;.]{0,40}(?:üzerine|üstüne)\s+çık", text):
        rules.append("close_above_bb_mid")
    return rules


MA = r"(?:günlük\s+)?(?:hareketli\s+)?ortalama\w*|sma\w*"
TREND_PATTERNS = [
    (rf"golden\s+cross|altın\s+kesişim|50\s*(?:{MA})?[^.?!]{{0,30}}200\s*(?:{MA})[^.?!]{{0,25}}"
     r"yukarı\s+kes", "sma_50_cross_above_sma_200"),
    (rf"death\s+cross|ölüm\s+kesişimi|50\s*(?:{MA})?[^.?!]{{0,30}}200\s*(?:{MA})[^.?!]{{0,25}}"
     r"aşağı\s+kes", "sma_50_cross_below_sma_200"),
    (r"macd[^.?!]{0,30}sinyal\w*[^.?!]{0,25}yukarı\s+kes|macd\s+al\s+sinyal|"
     r"macd[^.?!]{0,15}pozitif\s+kesişim", "macd_cross_above_macd_signal"),
    (r"macd[^.?!]{0,30}sinyal\w*[^.?!]{0,25}aşağı\s+kes|macd\s+sat\s+sinyal|"
     r"macd[^.?!]{0,15}negatif\s+kesişim", "macd_cross_below_macd_signal"),
    (r"200\s*günlük\s+(?:hareketli\s+)?ortalama\w*[^.?!]{0,20}(?:üzerine|üstüne)\s+çık",
     "close_cross_above_sma_200"),
    (r"200\s*günlük\s+(?:hareketli\s+)?ortalama\w*[^.?!]{0,20}altına\s+(?:in|düş)",
     "close_cross_below_sma_200"),
    (r"supertrend[^.?!]{0,30}(?:yukarı|yükseliş|al)\w*\s*(?:yön\w*|sinyal\w*)?\s*"
     r"(?:dön|ver|geç)", "supertrend_flip_up"),
    (r"supertrend[^.?!]{0,30}(?:aşağı|düşüş|sat)\w*\s*(?:yön\w*|sinyal\w*)?\s*"
     r"(?:dön|ver|geç)", "supertrend_flip_down"),
    (r"hacm\w*[^.?!]{0,30}(?:ortalama\w*|20\s*günlük\w*)[^.?!]{0,20}(\d+(?:[.,]\d+)?)\s*kat",
     "volume_ratio_above_{0}"),
]


def trend_rules(text: str) -> list[str]:
    """Moving-average, MACD, Supertrend and volume conditions named in the text."""
    out = []
    for rx, rule in TREND_PATTERNS:
        m = re.search(rx, text)
        if m:
            out.append(rule.format(*(g.replace(",", ".") for g in m.groups())))
    return list(dict.fromkeys(out))


def tickers_in(question: str, known) -> list[str]:
    hits = [(m.start(), t) for t in known
            for m in [re.search(rf"\b{re.escape(t)}\b", question)] if m]
    return [t for _, t in sorted(hits)]


def plan_augment(question: str, analysis_date: str, data_start: str,
                 known_tickers) -> Augment:
    q = " ".join(question.lower().split())
    cap = date.fromisoformat(analysis_date)
    tick = tickers_in(question, known_tickers)
    aug = Augment()
    if not tick:
        return aug
    main, others = tick[0], tick[1:]
    ranges = date_ranges(q, cap)
    months = event_months(q, cap)
    start0 = ranges[0][0].isoformat() if ranges else data_start
    end0 = ranges[0][1].isoformat() if ranges else analysis_date
    hz = horizons(q)
    earnings = None
    if EARNINGS_RE.search(q):
        m = QUARTER_RE.search(q)
        if m:
            yr, qn = int(m.group(1) or m.group(3)), int(m.group(2) or m.group(4))
            earnings = (yr, qn, date(yr, qn * 3, calendar.monthrange(yr, qn * 3)[1]))
            start0, end0 = earnings[2].isoformat(), analysis_date

    rule = RULE_RE.search(q)
    if rule:
        entry = (rsi_rules(rule.group("entry"), crossing=True) + band_rules(rule.group("entry"))
                 + trend_rules(rule.group("entry")))
        exit_ = (rsi_rules(rule.group("exit"), crossing=False) + band_rules(rule.group("exit"))
                 + trend_rules(rule.group("exit")))
        hold = HOLD_RE.search(rule.group("exit") + " sat")
        if entry and (exit_ or hold):
            names = ["örneklem içi", "örneklem dışı"]
            periods = [{"name": names[i] if len(ranges) > 1 else "dönem",
                        "start": a.isoformat(), "end": b.isoformat()}
                       for i, (a, b) in enumerate(ranges[:2])] or \
                [{"name": "dönem", "start": data_start, "end": analysis_date}]
            args = {"strategy": "rule", "ticker": main, "start": periods[0]["start"],
                    "end": periods[-1]["end"], "entry_rules": entry, "periods": periods}
            if exit_:
                args["exit_rules"] = exit_
            if hold:
                args["hold_days"] = int(hold.group(1))
            aug.calls.append(("run_backtest", args))
            aug.reasons.append("kural backtest'i soruda tanımlı")
        return aug

    if STATS_RE.search(q) and not re.search(r"bilanço", q):
        args = {"ticker": main, "start": start0, "end": end0, "stats": True,
                "benchmark": "XU100"}
        if others:
            args["peers"] = others
        aug.calls.append(("get_stock_history", args))
        aug.reasons.append("dönem istatistiği (getiri, düşüş, zirve/dip, endekse göre fark)")

    if SQUEEZE_RE.search(q):
        aug.calls.append(("detect_reversal_events",
                          {"ticker": main, "event_type": "bb_squeeze", "as_of": analysis_date,
                           "start": start0, "end": end0, "horizons": hz}))
        aug.reasons.append("Bollinger daralması ve kırılım")
    elif DIVERGENCE_RE.search(q):
        kind = "rsi_bearish_divergence" if re.search(r"negatif|ayı|bearish", q) \
            else "rsi_bullish_divergence"
        aug.calls.append(("detect_reversal_events",
                          {"ticker": main, "event_type": kind, "as_of": analysis_date,
                           "start": start0, "end": end0, "horizons": hz}))
        aug.reasons.append("RSI uyumsuzluğu taraması")
    else:
        rsi = rsi_rules(q, crossing=False) + trend_rules(q)
        rules = rsi + band_rules(q)
        compares = len(ranges) >= 2 or (months and not ranges)
        # a band-only question without periods to compare is what the event tool already
        # answers (lower-band touch statistics); only RSI thresholds or comparisons add a scan
        if rules and (rsi or compares):
            up = not all(r.startswith(("rsi_above", "rsi_ge", "high_above")) for r in rules)
            args = {"ticker": main, "event_type": "condition_scan", "as_of": analysis_date,
                    "rules": rules, "horizons": hz, "direction": "up" if up else "down"}
            if len(ranges) >= 2:
                labels = re.findall(r"\(([a-e])\)", q)
                args["segments"] = [{"name": labels[i] if i < len(labels) else f"dönem {i+1}",
                                     "start": a.isoformat(), "end": b.isoformat()}
                                    for i, (a, b) in enumerate(ranges)]
                args["start"] = min(a for a, _ in ranges).isoformat()
                args["end"] = max(b for _, b in ranges).isoformat()
            elif months and not ranges:
                args["segments"] = [{"name": n, "start": a.isoformat(), "end": b.isoformat()}
                                    for n, a, b in months]
                args["start"] = min(a for _, a, _ in months).isoformat()
                args["end"] = max(b for _, _, b in months).isoformat()
            else:
                args["start"], args["end"] = start0, end0
            aug.calls.append(("detect_reversal_events", args))
            aug.reasons.append("koşul taraması: " + ", ".join(rules))

    if earnings:
        yr, qn, qend = earnings
        aug.calls.append(("calculate_fundamental_change",
                          {"ticker": main, "start": qend.isoformat(), "end": analysis_date,
                           "include_momentum": True}))
        aug.reasons.append(f"{yr}Q{qn} bilanço tepkisi ve açıklama öncesi momentum")
    return aug
