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


# --- Pipeline control schemas ---


class DeviceInfo(BaseModel):
    """Audio input device information."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    is_default: bool = False


class ModelsInfo(BaseModel):
    """Available model options for pipeline configuration."""

    whisper_models: list[str]
    whisper_devices: list[str]
    whisper_compute_types: list[str]
    sentiment_models: list[str]
    ser_models: list[str]
    audio_sources: list[str]


class PipelineStateResponse(BaseModel):
    """Pipeline state for API response."""

    state: str
    error: str | None = None
    detail: str | None = None


class PipelineConfigResponse(BaseModel):
    """Current pipeline configuration."""

    audio_source: str
    microphone_device: int | None = None
    whisper_model_size: str
    whisper_device: str
    whisper_compute_type: str
    whisper_language: str | None = None
    whisper_beam_size: int = 5
    whisper_initial_prompt: str | None = None
    whisper_condition_on_previous_text: bool = True
    whisper_word_timestamps: bool = True
    whisper_repetition_penalty: float = 1.2
    sentiment_model_name: str
    sentiment_device: str
    ser_enabled: bool = False
    ser_model_name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
    ser_device: str = "cpu"
    ser_fusion_alpha: float = 0.6


class PipelineConfigUpdate(BaseModel):
    """Partial update to pipeline configuration. All fields optional."""

    audio_source: str | None = None
    microphone_device: int | None = None
    whisper_model_size: str | None = None
    whisper_device: str | None = None
    whisper_compute_type: str | None = None
    whisper_language: str | None = None
    whisper_beam_size: int | None = None
    whisper_initial_prompt: str | None = None
    whisper_condition_on_previous_text: bool | None = None
    whisper_word_timestamps: bool | None = None
    whisper_repetition_penalty: float | None = None
    sentiment_model_name: str | None = None
    sentiment_device: str | None = None
    ser_enabled: bool | None = None
    ser_model_name: str | None = None
    ser_device: str | None = None
    ser_fusion_alpha: float | None = None
