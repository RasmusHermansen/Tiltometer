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
    avg_logprob: float
    words: list[FakeWord] | None = None
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0


@dataclass
class FakeTranscribeInfo:
    """Minimal transcription info matching faster-whisper's interface."""

    language: str
    language_probability: float = 1.0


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


def _make_engine_with_model(
    settings: TiltometerSettings,
    fake_segments: list[FakeSegment],
    language: str = "en",
    language_probability: float = 1.0,
) -> tuple[FasterWhisperEngine, MagicMock]:
    """Create an engine with a pre-configured mock model."""
    engine = FasterWhisperEngine(settings)
    mock_model = MagicMock()
    fake_info = FakeTranscribeInfo(
        language=language, language_probability=language_probability
    )
    mock_model.transcribe.return_value = (iter(fake_segments), fake_info)
    engine._model = mock_model
    engine._ready = True
    return engine, mock_model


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
            FakeSegment(text=" hello world", avg_logprob=-0.1, words=fake_words),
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
            FakeSegment(text=" hello world", avg_logprob=-0.2, words=None),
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


class TestTranscribeParameterPassing:
    """Tests that transcription parameters are correctly forwarded."""

    async def test_language_passed_to_model(self, audio_chunk: np.ndarray) -> None:
        """Language setting is passed through to model.transcribe()."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language="da",
        )
        engine, mock_model = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hej verden", avg_logprob=-0.1)],
            language="da",
        )

        await engine.transcribe(audio_chunk)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["language"] == "da"

    async def test_initial_prompt_passed_to_model(
        self, audio_chunk: np.ndarray
    ) -> None:
        """Initial prompt is passed through to model.transcribe()."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_initial_prompt="Denne samtale er på dansk.",
        )
        engine, mock_model = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hej", avg_logprob=-0.1)],
        )

        await engine.transcribe(audio_chunk)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["initial_prompt"] == "Denne samtale er på dansk."

    async def test_beam_size_passed_to_model(self, audio_chunk: np.ndarray) -> None:
        """Beam size setting is passed through to model.transcribe()."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_beam_size=3,
        )
        engine, mock_model = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hello", avg_logprob=-0.1)],
        )

        await engine.transcribe(audio_chunk)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["beam_size"] == 3

    async def test_none_language_not_passed(self, audio_chunk: np.ndarray) -> None:
        """When language is None, it is not included in transcribe kwargs."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language=None,
        )
        engine, mock_model = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hello", avg_logprob=-0.1)],
        )

        await engine.transcribe(audio_chunk)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert "language" not in call_kwargs

    async def test_none_initial_prompt_not_passed(
        self, audio_chunk: np.ndarray
    ) -> None:
        """When initial_prompt is None, it is not included in transcribe kwargs."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_initial_prompt=None,
        )
        engine, mock_model = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hello", avg_logprob=-0.1)],
        )

        await engine.transcribe(audio_chunk)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert "initial_prompt" not in call_kwargs

    async def test_all_params_forwarded(self, audio_chunk: np.ndarray) -> None:
        """All transcription settings are forwarded to model.transcribe()."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language="da",
            whisper_beam_size=5,
            whisper_initial_prompt="Dansk samtale.",
            whisper_condition_on_previous_text=True,
            whisper_word_timestamps=True,
            whisper_repetition_penalty=1.2,
        )
        engine, mock_model = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hej", avg_logprob=-0.1)],
            language="da",
        )

        await engine.transcribe(audio_chunk)

        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["language"] == "da"
        assert call_kwargs["beam_size"] == 5
        assert call_kwargs["initial_prompt"] == "Dansk samtale."
        assert call_kwargs["condition_on_previous_text"] is True
        assert call_kwargs["word_timestamps"] is True
        assert call_kwargs["repetition_penalty"] == 1.2
        assert call_kwargs["vad_filter"] is False


class TestPostProcessingFilters:
    """Tests for post-processing quality filters."""

    async def test_no_speech_filter(self, audio_chunk: np.ndarray) -> None:
        """Segments with high no_speech_prob are filtered out."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(text=" real speech", avg_logprob=-0.1, no_speech_prob=0.1),
                FakeSegment(
                    text=" noise garbage", avg_logprob=-0.1, no_speech_prob=0.9
                ),
            ],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "real speech"

    async def test_compression_filter(self, audio_chunk: np.ndarray) -> None:
        """Segments with high compression_ratio are filtered out."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(
                    text=" normal text", avg_logprob=-0.1, compression_ratio=1.5
                ),
                FakeSegment(
                    text=" aaaaaaaaaa", avg_logprob=-0.1, compression_ratio=3.0
                ),
            ],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "normal text"

    async def test_low_logprob_filter(self, audio_chunk: np.ndarray) -> None:
        """Segments with very low avg_logprob are filtered out."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(text=" clear audio", avg_logprob=-0.3),
                FakeSegment(text=" mumble jumble", avg_logprob=-1.5),
            ],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "clear audio"

    async def test_repetition_filter(self, audio_chunk: np.ndarray) -> None:
        """Text with repeated phrases is filtered as hallucination."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        # All segments pass individual filters but combined text is repetitive
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(text=" thank you thank you thank you", avg_logprob=-0.1),
            ],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == ""
        assert result.confidence == 0.0

    async def test_min_length_filter(self, audio_chunk: np.ndarray) -> None:
        """Text shorter than 2 characters is returned as empty."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [FakeSegment(text=" .", avg_logprob=-0.1)],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == ""
        assert result.confidence == 0.0

    async def test_all_segments_filtered_returns_empty(
        self, audio_chunk: np.ndarray
    ) -> None:
        """When all segments are filtered, returns empty result."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(text=" noise", avg_logprob=-0.1, no_speech_prob=0.9),
                FakeSegment(text=" garbage", avg_logprob=-2.0),
            ],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == ""
        assert result.confidence == 0.0

    async def test_good_segments_pass_all_filters(
        self, audio_chunk: np.ndarray
    ) -> None:
        """Clean segments pass through all filters unchanged."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        fake_words = [
            FakeWord(word="hej", start=0.0, end=0.2, probability=0.95),
            FakeWord(word="verden", start=0.2, end=0.5, probability=0.92),
        ]
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(
                    text=" hej verden",
                    avg_logprob=-0.2,
                    words=fake_words,
                    no_speech_prob=0.05,
                    compression_ratio=1.2,
                ),
            ],
            language="da",
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "hej verden"
        assert result.language == "da"
        assert result.words is not None
        assert len(result.words) == 2

    async def test_mixed_quality_segments(self, audio_chunk: np.ndarray) -> None:
        """Only good segments are kept when mixed with bad ones."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [
                FakeSegment(text=" first good", avg_logprob=-0.2),
                FakeSegment(text=" noise", avg_logprob=-0.1, no_speech_prob=0.8),
                FakeSegment(text=" second good", avg_logprob=-0.3),
                FakeSegment(
                    text=" compressed", avg_logprob=-0.1, compression_ratio=3.0
                ),
                FakeSegment(text=" low conf", avg_logprob=-1.5),
            ],
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "first good second good"


class TestLanguageValidationFilter:
    """Tests for language validation filter."""

    async def test_forced_language_matches(self, audio_chunk: np.ndarray) -> None:
        """When forced language matches detected language, result passes."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language="da",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hej verden", avg_logprob=-0.2)],
            language="da",
            language_probability=0.95,
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "hej verden"
        assert result.language == "da"

    async def test_forced_language_mismatch_filtered(
        self, audio_chunk: np.ndarray
    ) -> None:
        """When forced language differs from detected, result is empty."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language="da",
        )
        engine, _ = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hello world", avg_logprob=-0.2)],
            language="en",
            language_probability=0.9,
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == ""
        assert result.confidence == 0.0

    async def test_auto_detect_high_confidence_passes(
        self, audio_chunk: np.ndarray
    ) -> None:
        """Auto-detect with high probability passes through."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language=None,
        )
        engine, _ = _make_engine_with_model(
            settings,
            [FakeSegment(text=" hello world", avg_logprob=-0.2)],
            language="en",
            language_probability=0.85,
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == "hello world"

    async def test_auto_detect_low_confidence_filtered(
        self, audio_chunk: np.ndarray
    ) -> None:
        """Auto-detect with low probability is filtered to empty."""
        settings = TiltometerSettings(
            whisper_model_size="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_language=None,
        )
        engine, _ = _make_engine_with_model(
            settings,
            [FakeSegment(text=" mumble", avg_logprob=-0.2)],
            language="en",
            language_probability=0.3,
        )

        result = await engine.transcribe(audio_chunk)

        assert result.text == ""
        assert result.confidence == 0.0
