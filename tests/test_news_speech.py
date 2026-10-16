import json
from pathlib import Path

import pandas as pd
import pytest

from bist_harness.data.news import (
    NewsDataError,
    extract_news_events,
    get_news_events,
    load_news_events,
    news_coverage,
)
from bist_harness.data.speech import (
    extract_speech_features,
    load_transcripts,
    verify_numeric_claims,
)
from bist_harness.llm import FakeLLM
from bist_harness.universe import load_universe

FIX = Path(__file__).parent / "fixtures"
SESSIONS = pd.bdate_range("2025-01-02", "2025-12-31")


@pytest.fixture
def tagged():
    events = load_news_events([FIX / "news_sample.csv"])
    return extract_news_events(events, load_universe(), SESSIONS,
                               aliases={"THYAO": ["Türk Hava Yolları"]})


def test_news_tags_categories_and_tickers(tagged):
    by_id = tagged.set_index("event_id")
    assert by_id.loc["N1", "tickers"] == ["TUPRS"]
    assert "earnings" in by_id.loc["N1", "categories"]
    assert "contract" in by_id.loc["N2", "categories"]
    assert by_id.loc["N3", "macro_topics"] == ["rates"]
    assert not by_id.loc["N3", "is_company_specific"]
    assert by_id.loc["N4", "tickers"] == ["THYAO"]
    assert "corporate_action" in by_id.loc["N4", "categories"]
    assert by_id.loc["N2", "sectors"] == ["Technology / Defense"]


def test_news_original_fields_preserved(tagged):
    raw = pd.read_csv(FIX / "news_sample.csv", dtype=str)
    assert tagged["headline"].tolist() == raw.sort_values("published_ts")["headline"].tolist()
    assert tagged["url"].str.startswith("https://").all()


def test_news_availability_after_close(tagged):
    by_id = tagged.set_index("event_id")
    assert by_id.loc["N1", "available_from"] == pd.Timestamp("2025-05-08")
    assert by_id.loc["N2", "available_from"] == pd.Timestamp("2025-05-09")
    assert by_id.loc["N4", "available_from"] == pd.Timestamp("2025-05-12")  # Saturday


def test_get_news_events_is_point_in_time(tagged):
    assert get_news_events(tagged, "2025-05-08", ticker="ASELS").empty
    assert len(get_news_events(tagged, "2025-05-09", ticker="ASELS")) == 1
    assert get_news_events(tagged, "2025-05-09", topic="rates")["event_id"].tolist() == ["N3"]
    assert get_news_events(tagged, "2025-07-01").empty  # outside 30-day lookback


def test_news_coverage_counts(tagged):
    cov = news_coverage(tagged, ["TUPRS", "MAVI"], "2025-01-01", "2025-12-31")
    assert cov["TUPRS"] == 1 and cov["MAVI"] == 0


def test_news_missing_columns_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("event_id,headline\n1,x\n")
    with pytest.raises(NewsDataError):
        load_news_events([bad])


def test_transcripts_load_and_reject_unapproved(tmp_path):
    segs = load_transcripts(FIX / "transcript_sample.jsonl")
    assert len(segs) == 2 and segs[0].published_ts == pd.Timestamp("2025-05-05 12:00")
    line = json.loads((FIX / "transcript_sample.jsonl").read_text().splitlines()[0])
    line["approved"] = False
    bad = tmp_path / "t.jsonl"
    bad.write_text(json.dumps(line))
    with pytest.raises(ValueError, match="approved"):
        load_transcripts(bad)


def _llm():
    good = json.dumps({
        "topics": ["inflation", "monetary policy"],
        "claims": [
            {"text": "Inflation is around 38 percent", "kind": "numeric",
             "subject": "TR_ECONOMY", "metric": "cpi_yoy", "value": 38, "unit": "percent"},
            {"text": "policy rate of 46 percent", "kind": "numeric", "subject": "TR_ECONOMY",
             "metric": "policy_rate", "value": 46, "unit": "percent"},
            {"text": "looks restrictive", "kind": "qualitative"},
        ],
        "stance": "neutral", "uncertainty": "medium",
    })
    return FakeLLM([f"```json\n{good}\n```", "not json at all"])


def test_extract_speech_features_keeps_source_metadata():
    feats = extract_speech_features(load_transcripts(FIX / "transcript_sample.jsonl"), _llm())
    first, second = feats.iloc[0], feats.iloc[1]
    assert first["url"] == "https://example.org/fixture-001" and first["start_s"] == 60
    assert first["stance"] == "neutral" and len(first["claims"]) == 3
    assert "LOW_TRANSCRIPT_QUALITY" in second["warnings"]
    assert "EXTRACTION_FAILED" in second["warnings"]


def test_numeric_claims_verified_against_tools():
    feats = extract_speech_features(load_transcripts(FIX / "transcript_sample.jsonl"), _llm())
    truth = {"cpi_yoy": 37.9, "policy_rate": 42.5}

    def resolver(subject, metric, as_of):
        assert as_of == pd.Timestamp("2025-05-05 12:00")
        return truth.get(metric)

    checked = verify_numeric_claims(feats, resolver).set_index("text")
    assert checked.loc["Inflation is around 38 percent", "status"] == "verified"
    assert checked.loc["policy rate of 46 percent", "status"] == "contradicted"
    assert checked.loc["looks restrictive", "status"] == "opinion"


def test_unresolvable_claim_is_unverifiable():
    feats = extract_speech_features(load_transcripts(FIX / "transcript_sample.jsonl"), _llm())
    checked = verify_numeric_claims(feats, lambda *a: None)
    assert set(checked["status"]) == {"unverifiable", "opinion"}


def test_get_news_events_empty_keeps_columns(tagged):
    out = get_news_events(tagged, "2025-05-09", ticker="MAVI")
    assert out.empty and "headline" in out.columns
