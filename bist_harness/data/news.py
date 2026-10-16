"""News / disclosure metadata layer (KAP and other legally accessible sources).

Only metadata are stored: timestamp, source, headline, URL, ticker and tags. News is context,
never a replacement for numerical market or fundamental data. Tagging is rule based and
deterministic; an optional LLM stance label may be added later but never overwrites the
original source fields.
"""

from __future__ import annotations

import re
from datetime import time
from pathlib import Path

import pandas as pd

from bist_harness.settings import DATA_DIR

NEWS_DIR = DATA_DIR / "manual" / "news"
SESSION_CLOSE = time(18, 0)
REQUIRED = ["event_id", "published_ts", "source", "headline", "url"]

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "earnings": ["finansal rapor", "finansal tablo", "bilanço", "net kar", "net dönem kar",
                 "faaliyet raporu", "earnings", "financial statement", "quarterly results"],
    "regulation": ["spk", "bddk", "epdk", "btk", "rekabet kurumu", "düzenleme", "yönetmelik",
                   "regulation", "regulator", "ceza", "fine"],
    "fx": ["döviz", "kur ", "dolar", "euro", "usd/try", "eur/try", "fx", "exchange rate"],
    "rates": ["faiz", "ppk", "para politikası", "politika faizi", "fed", "fomc",
              "interest rate", "policy rate", "rate hike", "rate cut"],
    "commodity": ["petrol", "brent", "doğalgaz", "altın", "emtia", "çelik fiyat", "oil",
                  "gold", "commodity", "natural gas"],
    "contract": ["sözleşme", "ihale", "sipariş", "anlaşma imza", "contract", "order",
                 "tender", "award"],
    "geopolitical": ["savaş", "jeopolitik", "yaptırım", "çatışma", "war", "sanction",
                     "geopolitical", "conflict"],
    "corporate_action": ["bedelsiz", "bedelli", "temettü", "kar payı", "sermaye artırımı",
                         "pay geri alım", "geri alım", "dividend", "buyback", "split"],
    "management": ["genel müdür", "yönetim kurulu", "atama", "istifa", "ceo", "appointment",
                   "resignation"],
}
MACRO_CATEGORIES = {"fx", "rates", "commodity", "geopolitical"}


class NewsDataError(ValueError):
    pass


def available_session(ts: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    """First session whose 18:00 close is after `ts`."""
    day = ts.normalize()
    same_day = day in sessions and ts.time() < SESSION_CLOSE
    pos = sessions.searchsorted(day, side="left" if same_day else "right")
    return sessions[pos] if pos < len(sessions) else pd.NaT


def load_news_events(paths: list[Path] | None = None, directory: Path = NEWS_DIR) -> pd.DataFrame:
    files = paths if paths is not None else sorted(Path(directory).glob("*.csv"))
    frames = []
    for path in files:
        df = pd.read_csv(path, dtype=str)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise NewsDataError(f"{Path(path).name}: missing columns {missing}")
        if df[REQUIRED].isna().any().any():
            raise NewsDataError(f"{Path(path).name}: empty required fields")
        df["published_ts"] = pd.to_datetime(df["published_ts"])
        for col in ("ticker", "kap_category", "language"):
            if col not in df.columns:
                df[col] = None
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=REQUIRED + ["ticker", "kap_category", "language"])
    out = pd.concat(frames, ignore_index=True)
    if out["event_id"].duplicated().any():
        raise NewsDataError("duplicate event_id")
    return out.sort_values("published_ts").reset_index(drop=True)


def _categories(text: str) -> list[str]:
    low = f" {text.lower()} "
    return sorted(c for c, words in CATEGORY_KEYWORDS.items() if any(w in low for w in words))


def _mentioned_tickers(text: str, tickers: list[str], aliases: dict[str, list[str]]) -> list[str]:
    found = set()
    upper = text.upper()
    for t in tickers:
        if re.search(rf"\b{re.escape(t)}\b", upper):
            found.add(t)
    low = text.lower()
    for t, names in aliases.items():
        if any(name.lower() in low for name in names):
            found.add(t)
    return sorted(found)


def extract_news_events(
    events: pd.DataFrame,
    universe: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    aliases: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Tag events with tickers, sectors, categories and point-in-time availability."""
    tickers = universe["ticker"].tolist()
    sector_of = dict(zip(universe["ticker"], universe["sector"], strict=True))
    aliases = aliases or {}
    out = events.copy()
    tagged_tickers, sectors, cats, macro = [], [], [], []
    for row in out.itertuples():
        text = f"{row.headline} {getattr(row, 'kap_category', '') or ''}"
        found = set(_mentioned_tickers(text, tickers, aliases))
        if isinstance(row.ticker, str) and row.ticker:
            found.add(row.ticker)
        found = sorted(found)
        c = _categories(text)
        tagged_tickers.append(found)
        sectors.append(sorted({sector_of[t] for t in found if t in sector_of}))
        cats.append(c)
        macro.append(sorted(set(c) & MACRO_CATEGORIES))
    out["tickers"] = tagged_tickers
    out["sectors"] = sectors
    out["categories"] = cats
    out["macro_topics"] = macro
    out["is_company_specific"] = out["tickers"].map(bool)
    sessions = pd.DatetimeIndex(sessions).sort_values()
    out["available_from"] = [available_session(ts, sessions) for ts in out["published_ts"]]
    return out


def get_news_events(
    tagged: pd.DataFrame,
    as_of: pd.Timestamp | str,
    ticker: str | None = None,
    topic: str | None = None,
    lookback_days: int = 30,
) -> pd.DataFrame:
    """Events public by the close of `as_of` within the lookback window."""
    t = pd.Timestamp(as_of)
    df = tagged[(tagged["available_from"] <= t)
                & (tagged["available_from"] > t - pd.Timedelta(days=lookback_days))]
    if ticker:
        df = df.loc[df["tickers"].map(lambda xs: ticker in xs).astype(bool).to_numpy()]
    if topic:
        df = df.loc[df["categories"].map(lambda xs: topic in xs).astype(bool).to_numpy()]
    return df.reset_index(drop=True)


def news_coverage(tagged: pd.DataFrame, tickers: list[str], start, end) -> pd.Series:
    """Number of company-specific events per ticker in [start, end]."""
    window = tagged[(tagged["available_from"] >= pd.Timestamp(start))
                    & (tagged["available_from"] <= pd.Timestamp(end))]
    counts = {t: int(window["tickers"].map(lambda xs, t=t: t in xs).sum()) for t in tickers}
    return pd.Series(counts, name="news_events")
