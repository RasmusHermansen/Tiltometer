"""Pydantic schemas for API responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EmotionScoreSchema(BaseModel):
    """Single emotion score in API response."""

    emotion: str
    score: float = Field(ge=0.0, le=1.0)


class SpeakerSchema(BaseModel):
    """Speaker summary for API response."""

    speaker_id: str
    speaker_name: str | None = None
    emotions: list[EmotionScoreSchema] = Field(default_factory=list)
    valence: float = 0.0
    arousal: float = 0.0
    primary_emotion: str | None = None


class SentimentEventSchema(BaseModel):
    """Sentiment analysis event for API/WebSocket."""

    speaker_id: str
    text: str
    emotions: list[EmotionScoreSchema]
    valence: float
    arousal: float
    primary_emotion: str
    confidence: float
    timestamp: float


class InfluenceScoreSchema(BaseModel):
    """Influence score for API/WebSocket."""

    speaker_id: str
    mood_shift_score: float
    consistency_score: float
    dominance_score: float
    polarity: float
    timestamp: float


class SessionSchema(BaseModel):
    """Session info for API response."""

    session_id: str | None = None
    audio_source: str | None = None
    started_at: float | None = None
    is_active: bool = False
    speakers: list[SpeakerSchema] = Field(default_factory=list)


class HealthSchema(BaseModel):
    """Health check response."""

    status: str = "ok"
    uptime_s: float = 0.0
    speakers_active: int = 0


class TimelinePointSchema(BaseModel):
    """Single point in session timeline."""

    timestamp: float
    speaker_id: str
    valence: float
    primary_emotion: str


# --- Session browser schemas ---


class SessionControlResponse(BaseModel):
    """Response for session start/stop actions."""

    session_id: str
    action: str
    timestamp: float


class SessionSummarySchema(BaseModel):
    """Summary of a session for the session list."""

    session_id: str
    audio_source: str | None = None
    started_at: float
    ended_at: float | None = None
    duration_s: float | None = None


class WordFrequencyItemSchema(BaseModel):
    """Single word frequency entry."""

    word: str
    count: int


class EmotionDistributionItemSchema(BaseModel):
    """Single emotion proportion entry."""

    emotion: str
    proportion: float


class SpeakerStatsSchema(BaseModel):
    """Per-speaker aggregated statistics."""

    speaker_id: str
    utterance_count: int
    avg_valence: float
    dominant_emotion: str | None = None


class InfluenceSummaryItemSchema(BaseModel):
    """Per-speaker influence summary."""

    speaker_id: str
    avg_dominance: float
    avg_mood_shift: float
    avg_consistency: float
    polarity: float


class SessionAggregationSchema(BaseModel):
    """Full aggregation data for a session."""

    session_id: str
    total_utterances: int
    word_frequency: list[WordFrequencyItemSchema]
    emotion_distribution: list[EmotionDistributionItemSchema]
    speaker_stats: list[SpeakerStatsSchema]
    influence_summary: list[InfluenceSummaryItemSchema]
