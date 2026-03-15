"""Tests for Wav2Vec2EmotionAnalyzer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tiltometer.analysis.ser_protocol import AudioEmotionResult
from tiltometer.analysis.ser_wav2vec2 import Wav2Vec2EmotionAnalyzer
from tiltometer.config import TiltometerSettings


@pytest.fixture
def settings() -> TiltometerSettings:
    """Settings with SER enabled."""
    return TiltometerSettings(
        ser_enabled=True,
        ser_model_name="test-ser-model",
        ser_device="cpu",
    )


@pytest.fixture
def audio_chunk() -> np.ndarray:
    """One second of silence at 16kHz."""
    return np.zeros(16000, dtype=np.float32)


@pytest.fixture
def mock_pipeline_output() -> list[dict[str, object]]:
    """Mock HuggingFace audio-classification output."""
    return [
        {"label": "angry", "score": 0.7},
        {"label": "neutral", "score": 0.15},
        {"label": "happy", "score": 0.1},
        {"label": "sad", "score": 0.05},
    ]


class TestWav2Vec2EmotionAnalyzer:
    """Tests for the Wav2Vec2EmotionAnalyzer class."""

    async def test_initialize_loads_pipeline(
        self, settings: TiltometerSettings
    ) -> None:
        """initialize() loads the HuggingFace pipeline."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)

        with patch.object(analyzer, "_create_pipeline", return_value=MagicMock()):
            await analyzer.initialize()
            assert analyzer.is_ready()

    async def test_not_ready_before_initialize(
        self, settings: TiltometerSettings
    ) -> None:
        """Analyzer is not ready before initialize()."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)
        assert not analyzer.is_ready()

    async def test_analyze_audio_raises_when_not_initialized(
        self,
        settings: TiltometerSettings,
        audio_chunk: np.ndarray,
    ) -> None:
        """analyze_audio raises RuntimeError when not initialized."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)
        with pytest.raises(RuntimeError, match="SER analyzer not initialized"):
            await analyzer.analyze_audio(audio_chunk)

    async def test_analyze_audio_returns_correct_type(
        self,
        settings: TiltometerSettings,
        audio_chunk: np.ndarray,
        mock_pipeline_output: list[dict[str, object]],
    ) -> None:
        """analyze_audio returns AudioEmotionResult with correct fields."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)
        mock_pipe = MagicMock(return_value=mock_pipeline_output)

        with patch.object(analyzer, "_create_pipeline", return_value=mock_pipe):
            await analyzer.initialize()

        result = await analyzer.analyze_audio(audio_chunk)

        assert isinstance(result, AudioEmotionResult)
        assert result.primary_emotion == "angry"
        assert result.confidence == 0.7
        assert result.model_name == "test-ser-model"
        assert len(result.emotions) == 4

    async def test_analyze_audio_emotion_scores(
        self,
        settings: TiltometerSettings,
        audio_chunk: np.ndarray,
        mock_pipeline_output: list[dict[str, object]],
    ) -> None:
        """analyze_audio returns correct emotion scores."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)
        mock_pipe = MagicMock(return_value=mock_pipeline_output)

        with patch.object(analyzer, "_create_pipeline", return_value=mock_pipe):
            await analyzer.initialize()

        result = await analyzer.analyze_audio(audio_chunk)

        score_dict = {e.emotion: e.score for e in result.emotions}
        assert score_dict["angry"] == 0.7
        assert score_dict["neutral"] == 0.15
        assert score_dict["happy"] == 0.1
        assert score_dict["sad"] == 0.05

    async def test_shutdown_clears_pipeline(self, settings: TiltometerSettings) -> None:
        """shutdown() clears the pipeline and sets not ready."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)

        with patch.object(analyzer, "_create_pipeline", return_value=MagicMock()):
            await analyzer.initialize()
            assert analyzer.is_ready()

        await analyzer.shutdown()
        assert not analyzer.is_ready()

    async def test_analyze_audio_passes_correct_input(
        self,
        settings: TiltometerSettings,
        audio_chunk: np.ndarray,
        mock_pipeline_output: list[dict[str, object]],
    ) -> None:
        """analyze_audio passes audio as dict with raw and sampling_rate."""
        analyzer = Wav2Vec2EmotionAnalyzer(settings)
        mock_pipe = MagicMock(return_value=mock_pipeline_output)

        with patch.object(analyzer, "_create_pipeline", return_value=mock_pipe):
            await analyzer.initialize()

        await analyzer.analyze_audio(audio_chunk, sample_rate=16000)

        call_args = mock_pipe.call_args[0][0]
        assert "raw" in call_args
        assert "sampling_rate" in call_args
        assert call_args["sampling_rate"] == 16000
        np.testing.assert_array_equal(call_args["raw"], audio_chunk)
