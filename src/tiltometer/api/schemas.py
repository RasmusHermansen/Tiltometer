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
