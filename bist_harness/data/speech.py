"""Speech intelligence: timestamped transcript segments from instructor-approved videos.

Expert commentary is contextual evidence, not ground truth. The LLM only extracts topics,
claims, stance and uncertainty; every numerical claim is checked against deterministic data
tools before it may enter the committed evidence set.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

from bist_harness.llm.client import LLMClient

LOW_QUALITY_THRESHOLD = 0.6
CLAIM_REL_TOL = 0.05
CLAIM_ABS_TOL = 0.5


class TranscriptSegment(BaseModel):
    video_id: str
    url: str
    speaker: str
    channel: str
    published_ts: pd.Timestamp
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    text: str
    transcript_source: Literal["captions", "whisper", "manual"]
    approved: bool
    quality: float | None = Field(default=None, ge=0, le=1)

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("published_ts", mode="before")
    @classmethod
    def _ts(cls, v):
        return pd.Timestamp(v)

    @field_validator("end_s")
    @classmethod
    def _end_after_start(cls, v, info):
        if "start_s" in info.data and v <= info.data["start_s"]:
            raise ValueError("end_s must be after start_s")
        return v


class Claim(BaseModel):
    text: str
    kind: Literal["numeric", "qualitative"]
    subject: str | None = None  # ticker, 'XU100', 'TR_ECONOMY', ...
    metric: str | None = None  # e.g. 'cpi_yoy', 'policy_rate', 'pe'
    value: float | None = None
    unit: str | None = None  # 'percent', 'ratio', 'TRY', ...


class SpeechFeatures(BaseModel):
    topics: list[str]
    claims: list[Claim]
    stance: Literal["bullish", "bearish", "neutral", "mixed"]
    uncertainty: Literal["low", "medium", "high"]


SYSTEM_PROMPT = (
    "You extract structured information from a finance commentary transcript segment. "
    "Do not add facts that are not in the text. Return only JSON with keys: topics (list of "
    "short strings), claims (list of {text, kind: numeric|qualitative, subject, metric, value, "
    "unit}), stance (bullish|bearish|neutral|mixed), uncertainty (low|medium|high)."
)


def load_transcripts(path: Path) -> list[TranscriptSegment]:
    """Load JSONL segments; unapproved videos are rejected."""
    segments = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        seg = TranscriptSegment.model_validate(json.loads(line))
        if not seg.approved:
            raise ValueError(f"line {n}: video {seg.video_id} is not instructor-approved")
        segments.append(seg)
    return segments


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def extract_speech_features(
    segments: list[TranscriptSegment], llm: LLMClient, run_id: str = "speech"
) -> pd.DataFrame:
    """One row per segment with LLM-extracted features plus source metadata."""
    rows = []
    for seg in segments:
        warnings = []
        if seg.quality is not None and seg.quality < LOW_QUALITY_THRESHOLD:
            warnings.append("LOW_TRANSCRIPT_QUALITY")
        resp = llm.generate(seg.text, system=SYSTEM_PROMPT, run_id=run_id)
        try:
            features = SpeechFeatures.model_validate(_parse_json(resp.text))
        except (ValueError, ValidationError):
            features = None
            warnings.append("EXTRACTION_FAILED")
        rows.append({
            "video_id": seg.video_id, "url": seg.url, "speaker": seg.speaker,
            "channel": seg.channel, "published_ts": seg.published_ts,
            "start_s": seg.start_s, "end_s": seg.end_s,
            "transcript_source": seg.transcript_source,
            "topics": features.topics if features else [],
            "claims": [c.model_dump() for c in features.claims] if features else [],
            "stance": features.stance if features else None,
            "uncertainty": features.uncertainty if features else None,
            "warnings": warnings,
            "llm_model": resp.model,
        })
    return pd.DataFrame(rows)


Resolver = Callable[[str | None, str | None, pd.Timestamp], float | None]


def verify_numeric_claims(
    features: pd.DataFrame,
    resolver: Resolver,
    rel_tol: float = CLAIM_REL_TOL,
    abs_tol: float = CLAIM_ABS_TOL,
) -> pd.DataFrame:
    """Check numeric claims against deterministic tool values at publication time.

    status: verified | contradicted | unverifiable. Qualitative claims stay 'opinion'.
    """
    rows = []
    for seg in features.itertuples():
        for claim in seg.claims:
            status, tool_value = "opinion", None
            if claim["kind"] == "numeric":
                tool_value = resolver(claim.get("subject"), claim.get("metric"),
                                      pd.Timestamp(seg.published_ts))
                if claim.get("value") is None or tool_value is None:
                    status = "unverifiable"
                else:
                    close = math.isclose(claim["value"], tool_value, rel_tol=rel_tol,
                                         abs_tol=abs_tol)
                    status = "verified" if close else "contradicted"
            rows.append({"video_id": seg.video_id, "url": seg.url, "speaker": seg.speaker,
                         "published_ts": seg.published_ts, "start_s": seg.start_s,
                         **claim, "tool_value": tool_value, "status": status})
    return pd.DataFrame(rows)
