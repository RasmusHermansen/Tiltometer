"""Tests for API Pydantic schemas."""

from __future__ import annotations

from tiltometer.api.schemas import (
    EmotionScoreSchema,
    HealthSchema,
    SentimentEventSchema,
    SessionSchema,
    SpeakerSchema,
    TimelinePointSchema,
)


class TestEmotionScoreSchema:
    """Tests for EmotionScoreSchema."""

    def test_valid_creation(self) -> None:
        """Emotion score with valid values creates successfully."""
        schema = EmotionScoreSchema(emotion="joy", score=0.85)
        assert schema.emotion == "joy"
        assert schema.score == 0.85

    def test_score_bounds(self) -> None:
        """Score at boundaries (0.0 and 1.0) is valid."""
        low = EmotionScoreSchema(emotion="anger", score=0.0)
        high = EmotionScoreSchema(emotion="joy", score=1.0)
        assert low.score == 0.0
        assert high.score == 1.0


class TestSpeakerSchema:
    """Tests for SpeakerSchema."""

    def test_defaults(self) -> None:
        """Speaker schema with only required field has correct defaults."""
        speaker = SpeakerSchema(speaker_id="user1")
        assert speaker.speaker_id == "user1"
        assert speaker.speaker_name is None
        assert speaker.emotions == []
        assert speaker.valence == 0.0
        assert speaker.arousal == 0.0
        assert speaker.primary_emotion is None

    def test_with_emotions(self) -> None:
        """Speaker schema with emotions list."""
        speaker = SpeakerSchema(
            speaker_id="user1",
            emotions=[
                EmotionScoreSchema(emotion="joy", score=0.9),
                EmotionScoreSchema(emotion="anger", score=0.1),
            ],
            valence=0.8,
            primary_emotion="joy",
        )
        assert len(speaker.emotions) == 2
        assert speaker.emotions[0].emotion == "joy"


class TestSentimentEventSchema:
    """Tests for SentimentEventSchema."""

    def test_all_fields_populated(self) -> None:
        """All fields in sentiment event schema are correctly assigned."""
        schema = SentimentEventSchema(
            speaker_id="user1",
            text="I am happy",
            emotions=[EmotionScoreSchema(emotion="joy", score=0.95)],
            valence=0.9,
            arousal=0.7,
            primary_emotion="joy",
            confidence=0.92,
            timestamp=1000.0,
        )
        assert schema.speaker_id == "user1"
        assert schema.text == "I am happy"
        assert schema.valence == 0.9
        assert schema.confidence == 0.92
        assert schema.timestamp == 1000.0


class TestHealthSchema:
    """Tests for HealthSchema."""

    def test_defaults(self) -> None:
        """Health schema defaults are sensible."""
        health = HealthSchema()
        assert health.status == "ok"
        assert health.uptime_s == 0.0
        assert health.speakers_active == 0


class TestSessionSchema:
    """Tests for SessionSchema."""

    def test_empty_session(self) -> None:
        """Empty session has correct defaults."""
        session = SessionSchema()
        assert session.session_id is None
        assert session.is_active is False
        assert session.speakers == []

    def test_with_speakers(self) -> None:
        """Session schema with speakers list."""
        session = SessionSchema(
            session_id="sess-1",
            is_active=True,
            speakers=[SpeakerSchema(speaker_id="user1")],
        )
        assert session.session_id == "sess-1"
        assert session.is_active is True
        assert len(session.speakers) == 1


class TestTimelinePointSchema:
    """Tests for TimelinePointSchema."""

    def test_creation(self) -> None:
        """Timeline point with all fields."""
        point = TimelinePointSchema(
            timestamp=1000.0,
            speaker_id="user1",
            valence=0.5,
            primary_emotion="joy",
        )
        assert point.timestamp == 1000.0
        assert point.speaker_id == "user1"
        assert point.valence == 0.5
        assert point.primary_emotion == "joy"
