"""Write the retrieval knowledge base (rag/knowledge_base.json).

    python scripts/build_rag.py
"""

from __future__ import annotations

import json

from bist_harness.rag.knowledge import KB_VERSION, build_documents
from bist_harness.rag.retriever import KB_PATH


def main() -> None:
    docs = build_documents()
    KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    KB_PATH.write_text(json.dumps({
        "version": KB_VERSION,
        "description": "Methodology, rules, definitions and sector maps for retrieval. Contains "
                       "no market numbers; numeric evidence comes only from tool outputs.",
        "retrieval": "BM25 (k1=1.5, b=0.75) over title+text, Turkish diacritics folded, "
                     "5-letter stems, top 3 per prompt, filtered by tag (plan/answer)",
        "documents": docs}, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {len(docs)} documents to {KB_PATH}")


if __name__ == "__main__":
    main()
