"""KAP (Public Disclosure Platform) disclosure metadata via KAP's public search endpoint.

Only metadata is stored: publish time, company, subject, summary, disclosure index and link. No
attachments, no authentication and no paywalled content. Requests are spaced and the date range
is split adaptively because one response is capped at MAX_ROWS rows.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from datetime import date, timedelta

import pandas as pd
import requests

KAP_URL = "https://www.kap.org.tr/tr/api/disclosure/members/byCriteria"
DISCLOSURE_URL = "https://www.kap.org.tr/tr/Bildirim/{index}"
MAX_ROWS = 2000
NOISE_SUBJECTS = ("Varant", "Sertifika", "Borçlanma Aracı", "Fon ", "Yatırım Kuruluşu")

HttpPost = Callable[..., requests.Response]


def _body(start: date, end: date) -> dict:
    return {"fromDate": start.isoformat(), "toDate": end.isoformat(), "memberType": "IGS",
            "mkkMemberOidList": [], "disclosureClass": "", "subjectList": [], "isLate": "",
            "mainSector": "", "sector": "", "subSector": "", "marketOid": "", "index": "",
            "bdkReview": "", "bdkMemberOidList": [], "year": "", "term": "", "ruleType": "",
            "period": "", "fromSrc": False, "srcCategory": "", "discIndex": []}


def fetch_range(start: date, end: date, http_post: HttpPost = requests.post,
                sleep_s: float = 1.5, sleep=time.sleep, max_retries: int = 6) -> list[dict]:
    """All disclosures between start and end; splits the range while a response is capped.
    HTTP 429 (rate limit) is retried with exponential backoff."""
    for attempt in range(max_retries + 1):
        resp = http_post(KAP_URL, json=_body(start, end), timeout=60)
        if resp.status_code != 429:
            break
        sleep(30 * 2 ** attempt)
    if resp.status_code != 200:
        raise RuntimeError(f"KAP {start}..{end}: HTTP {resp.status_code}")
    rows = resp.json()
    if sleep_s:
        sleep(sleep_s)
    if len(rows) >= MAX_ROWS and start < end:
        mid = start + (end - start) // 2
        return (fetch_range(start, mid, http_post, sleep_s, sleep, max_retries)
                + fetch_range(mid + timedelta(days=1), end, http_post, sleep_s, sleep,
                              max_retries))
    return rows


def fetch_kap_disclosures(start: date, end: date, tickers: Iterable[str], chunk_days: int = 3,
                          http_post: HttpPost = requests.post, sleep_s: float = 1.5,
                          sleep=time.sleep, log=None) -> pd.DataFrame:
    tickers = set(tickers)
    out = []
    day = start
    while day <= end:
        stop = min(end, day + timedelta(days=chunk_days - 1))
        for r in fetch_range(day, stop, http_post, sleep_s, sleep):
            codes = {c.strip() for c in (r.get("stockCodes") or "").split(",") if c.strip()}
            for t in sorted(codes & tickers):
                out.append({
                    "event_id": f"KAP{r['disclosureIndex']}-{t}",
                    "published_ts": pd.to_datetime(r["publishDate"], format="%d.%m.%Y %H:%M:%S"),
                    "source": "KAP",
                    "headline": f"{r.get('subject') or ''}: {r.get('summary') or ''}".strip(": "),
                    "url": DISCLOSURE_URL.format(index=r["disclosureIndex"]),
                    "ticker": t,
                    "kap_category": r.get("disclosureCategory") or r.get("disclosureClass"),
                    "kap_subject": r.get("subject"),
                    "language": "tr",
                })
        if log:
            log(f"{day}..{stop}: {len(out)} universe disclosures so far")
        day = stop + timedelta(days=1)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df = df.drop_duplicates("event_id").sort_values("published_ts").reset_index(drop=True)
    noise = df["kap_subject"].fillna("").str.contains("|".join(NOISE_SUBJECTS))
    df.attrs["noise_removed"] = int(noise.sum())
    return df[~noise].reset_index(drop=True)
