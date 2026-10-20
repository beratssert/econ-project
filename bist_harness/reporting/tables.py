"""Read tables back from the committed Markdown reports.

Scenario results must not be recomputed for figures (that would reopen the test window), so
figures are drawn from the report tables, which are the official record.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def read_md_table(path: Path, *headers: str) -> pd.DataFrame:
    """First pipe table after the given chain of headings (e.g. '## Test', '### Main')."""
    text = Path(path).read_text()
    for h in headers:
        pattern = re.compile(rf"^{re.escape(h)}\s*$", re.MULTILINE)
        m = pattern.search(text)
        if m is None:
            raise KeyError(f"heading {h!r} not found in {path}")
        text = text[m.end():]
    lines = [ln for ln in text.splitlines()]
    start = next(i for i, ln in enumerate(lines) if ln.startswith("|"))
    block = []
    for ln in lines[start:]:
        if not ln.startswith("|"):
            break
        block.append(ln)
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block]
    df = pd.DataFrame(rows[2:], columns=rows[0])
    missing = {"", "nan", "None", "NaN"}
    for col in df.columns:
        conv = pd.to_numeric(df[col].where(~df[col].isin(missing)), errors="coerce")
        if len(df) and conv.notna().sum() == (~df[col].isin(missing)).sum():
            df[col] = conv
    return df
