"""Tests for AudioEmotionAnalyzer protocol conformance."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

if TYPE_CHECKING:
    import numpy as np

from tiltometer.analysis.ser_protocol import (
    AudioEmotionAnalyzer,
    AudioEmotionResult,
    AudioEmotionScore,
)


class TestAudioEmotionDataTypes:
    """Tests for SER data types."""

    def test_audio_emotion_score_creation(self) -> None:
        """AudioEmotionScore can be created with emotion and score."""
        score = AudioEmotionScore(emotion="angry", score=0.85)
        assert score.emotion == "angry"
        assert score.score == 0.85

    def test_audio_emotion_score_is_frozen(self) -> None:
        """AudioEmotionScore is immutable."""
        score = AudioEmotionScore(emotion="angry", score=0.85)
        try:
            score.emotion = "happy"  # type: ignore[misc]
            raise AssertionError("Should not be mutable")
        except AttributeError:
            pass

    def test_audio_emotion_result_creation(self) -> None:
        """AudioEmotionResult can be created with all fields."""
        result = AudioEmotionResult(
            emotions=[
                AudioEmotionScore(emotion="angry", score=0.85),
                AudioEmotionScore(emotion="neutral", score=0.15),
            ],
            primary_emotion="angry",
            confidence=0.85,
            model_name="test-model",
        )
        assert result.primary_emotion == "angry"
        assert result.confidence == 0.85
        assert len(result.emotions) == 2
        assert result.model_name == "test-model"

    def test_audio_emotion_result_is_frozen(self) -> None:
        """AudioEmotionResult is immutable."""
        result = AudioEmotionResult(
            emotions=[],
            primary_emotion="neutral",
            confidence=0.5,
            model_name="test",
        )
        try:
            result.confidence = 0.9  # type: ignore[misc]
            raise AssertionError("Should not be mutable")
        except AttributeError:
            pass


class TestAudioEmotionAnalyzerProtocol:
    """Tests for AudioEmotionAnalyzer protocol conformance."""

    def test_conforming_class_is_instance(self) -> None:
        """A class implementing all methods satisfies the protocol."""

        class FakeAnalyzer:
            async def initialize(self) -> None:
                pass

            async def analyze_audio(
                self, audio: np.ndarray, sample_rate: int = 16000
            ) -> AudioEmotionResult:
                return AudioEmotionResult(
                    emotions=[],
                    primary_emotion="neutral",
                    confidence=0.0,
                    model_name="fake",
                )

            async def shutdown(self) -> None:
                pass

            def is_ready(self) -> bool:
                return True

        assert isinstance(FakeAnalyzer(), AudioEmotionAnalyzer)

    def test_non_conforming_class_is_not_instance(self) -> None:
        """A class missing methods does not satisfy the protocol."""

        class IncompleteAnalyzer:
            async def initialize(self) -> None:
                pass

        assert not isinstance(IncompleteAnalyzer(), AudioEmotionAnalyzer)

    def test_mock_satisfies_protocol(self) -> None:
        """An AsyncMock with correct methods satisfies the protocol check."""
        mock = AsyncMock()
        mock.initialize = AsyncMock()
        mock.analyze_audio = AsyncMock()
        mock.shutdown = AsyncMock()
        mock.is_ready = lambda: True
        assert isinstance(mock, AudioEmotionAnalyzer)
