"""Offline BM25 retrieval over the knowledge-base JSON (no embeddings, no network)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from bist_harness.settings import PROJECT_ROOT

KB_PATH = PROJECT_ROOT / "rag" / "knowledge_base.json"
FOLD = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")
STEM = 5  # crude Turkish suffix handling: compare the first five letters of each word


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().translate(FOLD))
    return [w[:STEM] for w in words if len(w) > 1]


class Retriever:
    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = documents
        self.k1, self.b = k1, b
        self.doc_tokens = [tokens(f"{d['title']} {d['title']} {d['text']}") for d in documents]
        self.avgdl = sum(map(len, self.doc_tokens)) / max(len(self.doc_tokens), 1)
        df = Counter(t for toks in self.doc_tokens for t in set(toks))
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(toks) for toks in self.doc_tokens]

    @classmethod
    def load(cls, path: Path = KB_PATH) -> Retriever:
        return cls(json.loads(Path(path).read_text())["documents"])

    def score(self, query: list[str], i: int) -> float:
        tf, dl, s = self.tf[i], len(self.doc_tokens[i]), 0.0
        for t in set(query):
            f = tf.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int = 3, purpose: str | None = None) -> list[dict]:
        q = tokens(query)
        scored = []
        for i, d in enumerate(self.docs):
            if purpose and purpose not in d.get("tags", []):
                continue
            s = self.score(q, i)
            if s > 0:
                scored.append((round(s, 4), d["id"], i))
        scored.sort(key=lambda x: (-x[0], x[1]))  # deterministic tie-break
        return [{**self.docs[i], "score": s} for s, _, i in scored[:k]]
