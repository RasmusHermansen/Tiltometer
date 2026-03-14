"""Tests for FasterWhisperEngine transcription implementation."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tiltometer.config import TiltometerSettings
from tiltometer.transcription.faster_whisper import FasterWhisperEngine
from tiltometer.transcription.protocol import TranscriptionEngine


@dataclass
class FakeWord:
    """Minimal word-level result matching faster-whisper's interface."""

    word: str
    start: float
    end: float
    probability: float


@dataclass
class FakeSegment:
    """Minimal segment result matching faster-whisper's interface."""

    text: str
    avg_log_prob: float
    words: list[FakeWord] | None = None


@dataclass
class FakeTranscribeInfo:
    """Minimal transcription info matching faster-whisper's interface."""

    language: str


@pytest.fixture
def settings() -> TiltometerSettings:
    """Settings with CPU device for testing."""
    return TiltometerSettings(
        whisper_model_size="tiny",
        whisper_device="cpu",
        whisper_compute_type="int8",
    )


@pytest.fixture
def engine(settings: TiltometerSettings) -> FasterWhisperEngine:
    """Uninitialized FasterWhisperEngine."""
    return FasterWhisperEngine(settings)


@pytest.fixture
def audio_chunk() -> np.ndarray:
    """One second of silence at 16kHz."""
    return np.zeros(16000, dtype=np.float32)


class TestFasterWhisperEngine:
    """Tests for the FasterWhisperEngine class."""

    async def test_initialize_loads_model(self, engine: FasterWhisperEngine) -> None:
        """initialize() loads the WhisperModel with correct parameters."""
        mock_model = MagicMock()
        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ) as mock_cls:
            await engine.initialize()

            mock_cls.assert_called_once_with("tiny", device="cpu", compute_type="int8")
            assert engine.is_ready()

    async def test_transcribe_returns_result(
        self, engine: FasterWhisperEngine, audio_chunk: np.ndarray
    ) -> None:
        """transcribe() returns a TranscriptionResult from model output."""
        fake_words = [
            FakeWord(word="hello", start=0.0, end=0.3, probability=0.95),
            FakeWord(word="world", start=0.3, end=0.6, probability=0.90),
        ]
        fake_segments = [
            FakeSegment(text=" hello world", avg_log_prob=-0.1, words=fake_words),
        ]
        fake_info = FakeTranscribeInfo(language="en")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(fake_segments), fake_info)

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            await engine.initialize()

        result = await engine.transcribe(audio_chunk)

        assert result.text == "hello world"
        assert result.language == "en"
        assert result.duration_s == 1.0
        assert result.words is not None
        assert len(result.words) == 2
        assert result.words[0].word == "hello"
        assert result.words[0].confidence == 0.95
        assert 0.0 <= result.confidence <= 1.0

    async def test_transcribe_empty_audio(
        self, engine: FasterWhisperEngine, audio_chunk: np.ndarray
    ) -> None:
        """transcribe() handles empty segments gracefully."""
        fake_info = FakeTranscribeInfo(language="en")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([]), fake_info)

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            await engine.initialize()

        result = await engine.transcribe(audio_chunk)

        assert result.text == ""
        assert result.language == "en"
        assert result.words is None
        assert result.confidence == 0.0

    async def test_transcribe_not_initialized(
        self, engine: FasterWhisperEngine, audio_chunk: np.ndarray
    ) -> None:
        """transcribe() raises RuntimeError before initialization."""
        with pytest.raises(RuntimeError, match="Engine not initialized"):
            await engine.transcribe(audio_chunk)

    async def test_shutdown_clears_model(self, engine: FasterWhisperEngine) -> None:
        """shutdown() sets model to None and is_ready to False."""
        mock_model = MagicMock()
        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            await engine.initialize()

        assert engine.is_ready()
        await engine.shutdown()
        assert not engine.is_ready()

    async def test_is_ready_states(self, engine: FasterWhisperEngine) -> None:
        """is_ready() tracks initialization and shutdown lifecycle."""
        assert not engine.is_ready()

        mock_model = MagicMock()
        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            await engine.initialize()
        assert engine.is_ready()

        await engine.shutdown()
        assert not engine.is_ready()

    def test_protocol_conformance(self, engine: FasterWhisperEngine) -> None:
        """FasterWhisperEngine conforms to the TranscriptionEngine protocol."""
        assert isinstance(engine, TranscriptionEngine)

    async def test_transcribe_segments_without_words(
        self, engine: FasterWhisperEngine, audio_chunk: np.ndarray
    ) -> None:
        """transcribe() handles segments that have no word-level timing."""
        fake_segments = [
            FakeSegment(text=" hello world", avg_log_prob=-0.2, words=None),
        ]
        fake_info = FakeTranscribeInfo(language="en")

        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(fake_segments), fake_info)

        with patch(
            "faster_whisper.WhisperModel",
            return_value=mock_model,
        ):
            await engine.initialize()

        result = await engine.transcribe(audio_chunk)

        assert result.text == "hello world"
        assert result.words is None
