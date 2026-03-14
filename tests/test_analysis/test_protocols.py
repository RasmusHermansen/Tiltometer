"""Tests for sentiment analysis protocols and data types."""

from __future__ import annotations

import pytest

from tiltometer.analysis.protocol import (
    EmotionScore,
    SentimentAnalyzer,
    SentimentResult,
)


class TestEmotionScore:
    """Tests for the EmotionScore frozen dataclass."""

    def test_creation(self) -> None:
        """EmotionScore can be created with valid fields."""
        score = EmotionScore(emotion="joy", score=0.85)
        assert score.emotion == "joy"
        assert score.score == 0.85

    def test_frozen(self) -> None:
        """EmotionScore is immutable."""
        score = EmotionScore(emotion="joy", score=0.85)
        with pytest.raises(AttributeError):
            score.emotion = "anger"  # type: ignore[misc]


class TestSentimentResult:
    """Tests for the SentimentResult frozen dataclass."""

    def test_creation(self) -> None:
        """SentimentResult can be created with all fields."""
        emotions = [
            EmotionScore(emotion="joy", score=0.8),
            EmotionScore(emotion="anger", score=0.1),
        ]
        result = SentimentResult(
            text="I'm happy today",
            emotions=emotions,
            valence=0.7,
            arousal=0.6,
            primary_emotion="joy",
            confidence=0.9,
            model_name="SamLowe/roberta-base-go_emotions",
        )
        assert result.text == "I'm happy today"
        assert len(result.emotions) == 2
        assert result.valence == 0.7
        assert result.arousal == 0.6
        assert result.primary_emotion == "joy"
        assert result.confidence == 0.9
        assert result.model_name == "SamLowe/roberta-base-go_emotions"

    def test_frozen(self) -> None:
        """SentimentResult is immutable."""
        result = SentimentResult(
            text="test",
            emotions=[],
            valence=0.0,
            arousal=0.0,
            primary_emotion="neutral",
            confidence=0.5,
            model_name="test-model",
        )
        with pytest.raises(AttributeError):
            result.text = "changed"  # type: ignore[misc]


class TestSentimentAnalyzerProtocol:
    """Tests for the SentimentAnalyzer protocol."""

    def test_conforming_class(self) -> None:
        """A class with all required methods conforms."""

        class MockAnalyzer:
            async def initialize(self) -> None:
                pass

            async def analyze(self, text: str) -> SentimentResult:
                return SentimentResult(
                    text=text,
                    emotions=[EmotionScore(emotion="joy", score=0.9)],
                    valence=0.8,
                    arousal=0.5,
                    primary_emotion="joy",
                    confidence=0.9,
                    model_name="mock",
                )

            async def shutdown(self) -> None:
                pass

            def is_ready(self) -> bool:
                return True

        assert isinstance(MockAnalyzer(), SentimentAnalyzer)

    def test_non_conforming_class(self) -> None:
        """A class missing required methods does not conform."""

        class NotAnAnalyzer:
            async def analyze(self, text: str) -> SentimentResult:
                return SentimentResult(
                    text=text,
                    emotions=[],
                    valence=0.0,
                    arousal=0.0,
                    primary_emotion="neutral",
                    confidence=0.5,
                    model_name="mock",
                )

        assert not isinstance(NotAnAnalyzer(), SentimentAnalyzer)
