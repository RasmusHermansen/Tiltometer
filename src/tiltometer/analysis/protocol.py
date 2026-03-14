"""Sentiment analysis protocol and result data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class EmotionScore:
    """Score for a single emotion category.

    Attributes:
        emotion: Name of the emotion (one of the 8 target emotions).
        score: Confidence score for this emotion (0.0 to 1.0).
    """

    emotion: str
    score: float


@dataclass(frozen=True)
class SentimentResult:
    """Complete sentiment analysis result for a text segment.

    Attributes:
        text: The input text that was analyzed.
        emotions: Scores for each target emotion.
        valence: Net sentiment polarity (-1.0 negative to 1.0 positive).
        arousal: Emotional intensity level (0.0 calm to 1.0 excited).
        primary_emotion: The dominant emotion by score.
        confidence: Overall analysis confidence (0.0 to 1.0).
        model_name: Identifier of the model used for analysis.
    """

    text: str
    emotions: list[EmotionScore]
    valence: float
    arousal: float
    primary_emotion: str
    confidence: float
    model_name: str


@runtime_checkable
class SentimentAnalyzer(Protocol):
    """Protocol for sentiment analysis engines.

    Implementations wrap a specific NLP model (e.g., GoEmotions via
    HuggingFace) and provide a unified async interface for the pipeline.
    """

    async def initialize(self) -> None:
        """Load the model into memory and prepare for inference."""
        ...

    async def analyze(self, text: str) -> SentimentResult:
        """Analyze the sentiment of a text segment.

        Args:
            text: The text to analyze.

        Returns:
            Sentiment result with emotion scores and derived metrics.
        """
        ...

    async def shutdown(self) -> None:
        """Unload the model and release resources."""
        ...

    def is_ready(self) -> bool:
        """Check whether the analyzer is initialized and ready.

        Returns:
            True if the analyzer is ready to process text.
        """
        ...
