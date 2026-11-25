import json

from bist_harness.rag.knowledge import build_documents
from bist_harness.rag.retriever import KB_PATH, Retriever, tokens


def test_committed_knowledge_base_is_in_sync():
    committed = json.loads(KB_PATH.read_text())["documents"]
    assert committed == json.loads(json.dumps(build_documents(), ensure_ascii=False))


def test_documents_have_source_metadata_and_no_market_numbers():
    import re

    for d in build_documents():
        assert {"id", "title", "text", "source", "source_type", "section", "version",
                "date", "tags"} <= set(d)
        # rules and definitions only: no percentages or prices
        assert not re.search(r"\d+[.,]\d+\s*%|%\s*\d", d["text"]), d["id"]


def test_turkish_folding_and_stems():
    assert tokens("Perakende sektöründe") == tokens("perakende SEKTORUNDE")
    assert tokens("bankacılık")[0] == tokens("bankalar")[0]


def test_retrieval_finds_relevant_rules():
    r = Retriever.load()
    top = [h["id"] for h in r.search("Perakende sektöründe BIMAS MGROS MAVI geride kalan",
                                     purpose="plan")]
    assert "sector-retail-trade" in top and "scenario-catchup" in top
    assert r.search("EREGL alayım mı hedef fiyat", purpose="answer")[0]["id"] == \
        "rule-no-advice"
    assert "scenario-reversal" in [h["id"] for h in r.search(
        "ASELS alt Bollinger bandına kaç kez dokundu", purpose="plan")]
    assert "scenario-fundamental" in [h["id"] for h in r.search(
        "TUPRS FAVÖK marjı Net Borç/FAVÖK", purpose="plan")]
    a = r.search("Bankacılık sektörü geride kalan", k=3)
    assert a == r.search("Bankacılık sektörü geride kalan", k=3)  # deterministic
    assert r.search("zzzz qqqq") == []
