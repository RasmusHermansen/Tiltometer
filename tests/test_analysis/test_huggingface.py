"""Tests for HuggingFaceAnalyzer sentiment analysis implementation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tiltometer.analysis.huggingface import HuggingFaceAnalyzer
from tiltometer.analysis.protocol import SentimentAnalyzer, SentimentResult
from tiltometer.config import TiltometerSettings


@pytest.fixture
def settings() -> TiltometerSettings:
    """Settings for testing."""
    return TiltometerSettings(
        sentiment_model_name="test-model/go_emotions",
        sentiment_device="cpu",
    )


@pytest.fixture
def analyzer(settings: TiltometerSettings) -> HuggingFaceAnalyzer:
    """Uninitialized HuggingFaceAnalyzer."""
    return HuggingFaceAnalyzer(settings)


@pytest.fixture
def mock_pipeline_output() -> list[list[dict[str, object]]]:
    """Fake pipeline output mimicking GoEmotions multi-label output."""
    return [
        [
            {"label": "joy", "score": 0.85},
            {"label": "amusement", "score": 0.3},
            {"label": "anger", "score": 0.05},
            {"label": "optimism", "score": 0.4},
            {"label": "neutral", "score": 0.1},
        ]
    ]


async def _init_with_mock(
    analyzer: HuggingFaceAnalyzer,
    mock_pipe: MagicMock,
) -> None:
    """Initialize analyzer with a mock pipeline, bypassing model loading."""
    with patch.object(analyzer, "_create_pipeline", return_value=mock_pipe):
        await analyzer.initialize()


class TestHuggingFaceAnalyzer:
    """Tests for the HuggingFaceAnalyzer class."""

    async def test_initialize_creates_pipeline(
        self, analyzer: HuggingFaceAnalyzer
    ) -> None:
        """initialize() loads a pipeline and sets ready state."""
        mock_pipe = MagicMock()
        with patch.object(
            analyzer, "_create_pipeline", return_value=mock_pipe
        ) as mock_create:
            await analyzer.initialize()

            mock_create.assert_called_once()
            assert analyzer.is_ready()

    async def test_analyze_returns_result(
        self,
        analyzer: HuggingFaceAnalyzer,
        mock_pipeline_output: list[list[dict[str, object]]],
    ) -> None:
        """analyze() returns a SentimentResult with correct fields."""
        mock_pipe = MagicMock(return_value=mock_pipeline_output)
        await _init_with_mock(analyzer, mock_pipe)

        result = await analyzer.analyze("I'm so happy today!")

        assert isinstance(result, SentimentResult)
        assert result.text == "I'm so happy today!"
        assert result.model_name == "test-model/go_emotions"
        assert len(result.emotions) == 8
        assert -1.0 <= result.valence <= 1.0
        assert 0.0 <= result.arousal <= 1.0
        assert result.primary_emotion in [e.emotion for e in result.emotions]
        assert result.confidence == 0.85  # max raw score

    async def test_analyze_positive_valence(
        self,
        analyzer: HuggingFaceAnalyzer,
        mock_pipeline_output: list[list[dict[str, object]]],
    ) -> None:
        """analyze() computes positive valence for joyful input."""
        mock_pipe = MagicMock(return_value=mock_pipeline_output)
        await _init_with_mock(analyzer, mock_pipe)

        result = await analyzer.analyze("I'm so happy today!")

        # joy=0.85, amusement=0.3, optimism=0.4 -> positive dominant
        assert result.valence > 0.0

    async def test_analyze_not_initialized(self, analyzer: HuggingFaceAnalyzer) -> None:
        """analyze() raises RuntimeError before initialization."""
        with pytest.raises(RuntimeError, match="Analyzer not initialized"):
            await analyzer.analyze("test")

    async def test_shutdown(self, analyzer: HuggingFaceAnalyzer) -> None:
        """shutdown() sets ready to False."""
        mock_pipe = MagicMock()
        await _init_with_mock(analyzer, mock_pipe)

        assert analyzer.is_ready()
        await analyzer.shutdown()
        assert not analyzer.is_ready()

    async def test_is_ready_states(self, analyzer: HuggingFaceAnalyzer) -> None:
        """is_ready() tracks lifecycle correctly."""
        assert not analyzer.is_ready()

        mock_pipe = MagicMock()
        await _init_with_mock(analyzer, mock_pipe)
        assert analyzer.is_ready()

        await analyzer.shutdown()
        assert not analyzer.is_ready()

    def test_protocol_conformance(self, analyzer: HuggingFaceAnalyzer) -> None:
        """HuggingFaceAnalyzer conforms to the SentimentAnalyzer protocol."""
        assert isinstance(analyzer, SentimentAnalyzer)
