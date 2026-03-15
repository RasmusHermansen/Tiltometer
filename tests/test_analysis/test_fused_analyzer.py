"""Tests for FusedAnalyzer — text + audio emotion fusion."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tiltometer.analysis.emotion_mapping import TARGET_EMOTIONS
from tiltometer.analysis.fused_analyzer import FusedAnalyzer
from tiltometer.analysis.protocol import EmotionScore, SentimentResult
from tiltometer.analysis.ser_protocol import AudioEmotionResult, AudioEmotionScore


@pytest.fixture
def text_result() -> SentimentResult:
    """Mock text sentiment result."""
    return SentimentResult(
        text="hello",
        emotions=[
            EmotionScore(emotion="confidence", score=0.5),
            EmotionScore(emotion="excitement", score=0.8),
            EmotionScore(emotion="encouragement", score=0.1),
            EmotionScore(emotion="relief", score=0.2),
            EmotionScore(emotion="anxiety", score=0.05),
            EmotionScore(emotion="frustration", score=0.02),
            EmotionScore(emotion="anger", score=0.01),
            EmotionScore(emotion="confusion", score=0.01),
        ],
        valence=0.8,
        arousal=0.5,
        primary_emotion="excitement",
        confidence=0.8,
        model_name="SamLowe/roberta-base-go_emotions",
    )


@pytest.fixture
def audio_result() -> AudioEmotionResult:
    """Mock audio emotion result — angry tone."""
    return AudioEmotionResult(
        emotions=[
            AudioEmotionScore(emotion="angry", score=0.7),
            AudioEmotionScore(emotion="neutral", score=0.2),
            AudioEmotionScore(emotion="happy", score=0.1),
        ],
        primary_emotion="angry",
        confidence=0.7,
        model_name="test-ser",
    )


@pytest.fixture
def mock_text_analyzer(text_result: SentimentResult) -> MagicMock:
    """Mock HuggingFaceAnalyzer."""
    analyzer = MagicMock()
    analyzer.analyze = AsyncMock(return_value=text_result)
    analyzer.initialize = AsyncMock()
    analyzer.shutdown = AsyncMock()
    analyzer.is_ready = MagicMock(return_value=True)
    return analyzer


@pytest.fixture
def mock_audio_analyzer(audio_result: AudioEmotionResult) -> MagicMock:
    """Mock Wav2Vec2EmotionAnalyzer."""
    analyzer = MagicMock()
    analyzer.analyze_audio = AsyncMock(return_value=audio_result)
    analyzer.initialize = AsyncMock()
    analyzer.shutdown = AsyncMock()
    analyzer.is_ready = MagicMock(return_value=True)
    return analyzer


@pytest.fixture
def audio_chunk() -> np.ndarray:
    """One second of silence at 16kHz."""
    return np.zeros(16000, dtype=np.float32)


class TestFusedAnalyzer:
    """Tests for FusedAnalyzer."""

    async def test_analyze_returns_sentiment_result(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """analyze() returns a SentimentResult."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        result = await fused.analyze("hello", audio_chunk)
        assert isinstance(result, SentimentResult)

    async def test_analyze_has_8_emotions(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """Fused result has exactly 8 target emotions."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        result = await fused.analyze("hello", audio_chunk)
        assert len(result.emotions) == 8
        emotion_names = [e.emotion for e in result.emotions]
        assert emotion_names == TARGET_EMOTIONS

    async def test_model_name_is_fused(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """model_name indicates fusion."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        result = await fused.analyze("hello", audio_chunk)
        assert result.model_name == "fused:go_emotions+wav2vec2-ser"

    async def test_alpha_1_is_text_only(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        text_result: SentimentResult,
        audio_chunk: np.ndarray,
    ) -> None:
        """alpha=1.0 gives text-only scores."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=1.0)
        result = await fused.analyze("hello", audio_chunk)
        for fused_e, text_e in zip(result.emotions, text_result.emotions, strict=True):
            assert abs(fused_e.score - text_e.score) < 1e-6

    async def test_alpha_0_is_audio_only(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """alpha=0.0 gives audio-only mapped scores."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.0)
        result = await fused.analyze("hello", audio_chunk)
        # angry=0.7 -> anger=0.7, neutral=0.2 -> anger=0.02, total anger=0.72
        result_dict = {e.emotion: e.score for e in result.emotions}
        assert result_dict["anger"] == pytest.approx(0.72, abs=0.01)
        # angry=0.7 -> frustration=0.35, neutral=0.2 -> frustration=0.02, total=0.37
        assert result_dict["frustration"] == pytest.approx(0.37, abs=0.05)

    async def test_fusion_blends_scores(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """Default alpha=0.6 blends text and audio scores."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        result = await fused.analyze("hello", audio_chunk)
        result_dict = {e.emotion: e.score for e in result.emotions}
        # anger: text=0.01, audio_mapped=0.7 -> 0.6*0.01 + 0.4*0.7 = 0.286
        expected_anger = 0.6 * 0.01 + 0.4 * 0.7
        assert result_dict["anger"] == pytest.approx(expected_anger, abs=0.01)

    async def test_both_analyzers_called_concurrently(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """Both analyzers are called."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        await fused.analyze("hello", audio_chunk)
        mock_text_analyzer.analyze.assert_called_once_with("hello")
        mock_audio_analyzer.analyze_audio.assert_called_once()

    async def test_initialize_delegates_to_both(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
    ) -> None:
        """initialize() calls both analyzers."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer)
        await fused.initialize()
        mock_text_analyzer.initialize.assert_called_once()
        mock_audio_analyzer.initialize.assert_called_once()

    async def test_shutdown_delegates_to_both(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
    ) -> None:
        """shutdown() calls both analyzers."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer)
        await fused.shutdown()
        mock_text_analyzer.shutdown.assert_called_once()
        mock_audio_analyzer.shutdown.assert_called_once()

    def test_is_ready_both_ready(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
    ) -> None:
        """is_ready() returns True when both are ready."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer)
        assert fused.is_ready()

    def test_is_ready_text_not_ready(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
    ) -> None:
        """is_ready() returns False when text analyzer not ready."""
        mock_text_analyzer.is_ready.return_value = False
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer)
        assert not fused.is_ready()

    def test_is_ready_audio_not_ready(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
    ) -> None:
        """is_ready() returns False when audio analyzer not ready."""
        mock_audio_analyzer.is_ready.return_value = False
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer)
        assert not fused.is_ready()

    async def test_valence_and_arousal_recomputed(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """Valence and arousal are recomputed from fused emotions."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        result = await fused.analyze("hello", audio_chunk)
        # Valence and arousal should be floats in expected ranges
        assert -1.0 <= result.valence <= 1.0
        assert 0.0 <= result.arousal <= 1.0

    async def test_scores_are_clamped(
        self,
        mock_text_analyzer: MagicMock,
        mock_audio_analyzer: MagicMock,
        audio_chunk: np.ndarray,
    ) -> None:
        """All fused scores are in [0.0, 1.0]."""
        fused = FusedAnalyzer(mock_text_analyzer, mock_audio_analyzer, alpha=0.6)
        result = await fused.analyze("hello", audio_chunk)
        for e in result.emotions:
            assert 0.0 <= e.score <= 1.0
