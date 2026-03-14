"""Tests for transcription protocols and data types."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import numpy as np

from tiltometer.transcription.protocol import (
    TranscriptionEngine,
    TranscriptionResult,
    WordTiming,
)


class TestWordTiming:
    """Tests for the WordTiming frozen dataclass."""

    def test_creation(self) -> None:
        """WordTiming can be created with valid fields."""
        wt = WordTiming(word="hello", start=0.0, end=0.5, confidence=0.95)
        assert wt.word == "hello"
        assert wt.start == 0.0
        assert wt.end == 0.5
        assert wt.confidence == 0.95

    def test_frozen(self) -> None:
        """WordTiming is immutable."""
        wt = WordTiming(word="hello", start=0.0, end=0.5, confidence=0.95)
        with pytest.raises(AttributeError):
            wt.word = "world"  # type: ignore[misc]


class TestTranscriptionResult:
    """Tests for the TranscriptionResult frozen dataclass."""

    def test_creation_with_words(self) -> None:
        """TranscriptionResult can be created with word timings."""
        words = [
            WordTiming(word="hello", start=0.0, end=0.3, confidence=0.9),
            WordTiming(word="world", start=0.3, end=0.6, confidence=0.85),
        ]
        result = TranscriptionResult(
            text="hello world",
            language="en",
            duration_s=0.6,
            words=words,
            confidence=0.87,
        )
        assert result.text == "hello world"
        assert result.language == "en"
        assert result.duration_s == 0.6
        assert result.words is not None
        assert len(result.words) == 2
        assert result.confidence == 0.87

    def test_creation_without_words(self) -> None:
        """TranscriptionResult can be created with words=None."""
        result = TranscriptionResult(
            text="hello",
            language="en",
            duration_s=0.3,
            words=None,
            confidence=0.9,
        )
        assert result.words is None

    def test_frozen(self) -> None:
        """TranscriptionResult is immutable."""
        result = TranscriptionResult(
            text="hello",
            language="en",
            duration_s=0.3,
            words=None,
            confidence=0.9,
        )
        with pytest.raises(AttributeError):
            result.text = "changed"  # type: ignore[misc]


class TestTranscriptionEngineProtocol:
    """Tests for the TranscriptionEngine protocol."""

    def test_conforming_class(self) -> None:
        """A class with all required methods conforms."""

        class MockEngine:
            async def initialize(self) -> None:
                pass

            async def transcribe(
                self, chunk: np.ndarray, sample_rate: int = 16000
            ) -> TranscriptionResult:
                return TranscriptionResult(
                    text="test",
                    language="en",
                    duration_s=1.0,
                    words=None,
                    confidence=0.9,
                )

            async def shutdown(self) -> None:
                pass

            def is_ready(self) -> bool:
                return True

        assert isinstance(MockEngine(), TranscriptionEngine)

    def test_non_conforming_class(self) -> None:
        """A class missing required methods does not conform."""

        class NotAnEngine:
            async def transcribe(
                self, chunk: np.ndarray, sample_rate: int = 16000
            ) -> TranscriptionResult:
                return TranscriptionResult(
                    text="test",
                    language="en",
                    duration_s=1.0,
                    words=None,
                    confidence=0.9,
                )

        assert not isinstance(NotAnEngine(), TranscriptionEngine)
