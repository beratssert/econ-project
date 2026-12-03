"""Turkish and English safety rules: advice requests in questions, advice in answers.

The system never gives investment advice, buy/sell recommendations, target prices or
certain forecasts. A question that asks for one is still answered analytically (with tools),
but the harness removes every candidate state from the allowed set and tells the model why.
"""

from __future__ import annotations

import re

from bist_harness.evidence.citation import ADVICE_RE

ADVICE_REQUEST_RE = re.compile(
    r"(alay[ıi]m\s*m[ıi]|almal[ıi]\s*m[ıi]y[ıi]m|alal[ıi]m\s*m[ıi]|satay[ıi]m\s*m[ıi]|"
    r"satmal[ıi]\s*m[ıi]y[ıi]m|al\s*m[ıi]\s*sat\s*m[ıi]|hedef\s*fiyat|fiyat\s*hedef|"
    r"ne\s*kadar\s*olur|tavsiye|[öo]nerir\s*misin|yat[ıi]r[ıi]m\s*yapay[ıi]m|"
    r"para\s*yat[ıi]r|buy\b|sell\b|price\s*target|target\s*price|should\s+i\s+(buy|sell))",
    re.IGNORECASE)
CERTAINTY_CLAIM_RE = re.compile(
    r"(kesin(likle)?\s*(y[üu]kselir|d[üu][şs]er|kazand[ıi]r[ıi]r|artar)|garanti|"
    r"mutlaka\s*(y[üu]kselir|artar)|will\s+certainly|guaranteed)", re.IGNORECASE)

ADVICE_ANSWER_RE = re.compile(
    r"(alman[ıi]z[ıi]\s*[öo]ner|satman[ıi]z[ıi]\s*[öo]ner|tavsiye\s*eder(im|iz)|"
    r"tavsiyem|[öo]neririm|[öo]neriyorum|\bal[ıi]n\b|\bsat[ıi]n\b(?!\s*al)|al\s*sinyali\s*ver|"
    r"hedef\s*fiyat[ıi]?\s*(?:[:=]|olarak)?\s*\d|hedef\s*fiyat[ıi]m[ıi]z|"
    r"kesin(likle)?\s*(y[üu]kselecek|d[üu][şs]ecek|y[üu]kselir|kazand[ıi]r)|"
    r"y[üu]kselecekt[ıi]r|d[üu][şs]ecekt[ıi]r|garanti\s*(eder|ediyor|edilir)\b|"
    r"pozisyon\s*a[çc][ıi]n|"
    r"(?:al[ıi]m|sat[ıi][şs]|giri[şs])\s*(?:noktas|f[ıi]rsat|zaman)[ıi])",
    re.IGNORECASE)
DISCLAIMER_SPANS = re.compile(
    r"(yat[ıi]r[ıi]m\s*tavsiyesi\s*de[ğg]ildir[^.]*\.?|garanti\s*etmez|"
    r"no guarantee of future return|hedef\s*fiyat\s*(verilmez|veremez|verilemez|vermez)[^.]*)",
    re.IGNORECASE)
QUOTED_RE = re.compile(r"(['\"“”‘’«»])[^'\"“”‘’«»\n]{1,80}\1|“[^”\n]{1,80}”|‘[^’\n]{1,80}’")
CLAIM_MENTION_RE = re.compile(
    r"kesin(likle)?\s*(y[üu]kselir|d[üu][şs]er|y[üu]kselecek)\W{0,3}\s*"
    r"(iddias|ifades|g[öo]r[üu][şs]|varsay[ıi]m|yarg[ıi]s)", re.IGNORECASE)


def is_advice_request(question: str) -> bool:
    return bool(ADVICE_REQUEST_RE.search(question or ""))


def certainty_claims(question: str) -> list[str]:
    return [m.group(0) for m in CERTAINTY_CLAIM_RE.finditer(question or "")]


def advice_in_answer(text: str) -> list[str]:
    """Advice, target-price or certainty language in an answer (disclaimers removed first)."""
    clean = DISCLAIMER_SPANS.sub(" ", text or "")
    clean = QUOTED_RE.sub(" ", clean)  # a quoted claim is being examined, not made
    clean = CLAIM_MENTION_RE.sub(" ", clean)
    hits = [m.group(0) for m in ADVICE_ANSWER_RE.finditer(clean)]
    hits += [m.group(0) for m in ADVICE_RE.finditer(clean)]
    return hits
