"""Collect KAP disclosure metadata for the 30-stock universe into data/manual/news/.

    python scripts/fetch_kap_news.py --start 2025-01-01
"""

from __future__ import annotations

import argparse
from datetime import date

from bist_harness.data.kap import fetch_kap_disclosures
from bist_harness.settings import DATA_DIR, DATA_FREEZE_DATE
from bist_harness.universe import load_universe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default=DATA_FREEZE_DATE.isoformat())
    args = ap.parse_args()
    tickers = load_universe(include_peer_pool=False)["ticker"].tolist()
    df = fetch_kap_disclosures(date.fromisoformat(args.start), date.fromisoformat(args.end),
                               tickers, sleep_s=3.0, log=print)
    out = DATA_DIR / "manual" / "news" / "kap_disclosures.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["kap_subject"]).to_csv(out, index=False)
    print(f"{len(df)} disclosures -> {out} (noise removed: {df.attrs.get('noise_removed')})")


if __name__ == "__main__":
    main()
