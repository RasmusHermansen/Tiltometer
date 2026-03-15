"""Speech Emotion Recognition protocol and data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class AudioEmotionScore:
    """Score for a single audio emotion category.

    Attributes:
        emotion: Raw SER label (e.g. "angry", "calm").
        score: Confidence score for this emotion (0.0 to 1.0).
    """

    emotion: str
    score: float


@dataclass(frozen=True)
class AudioEmotionResult:
    """Complete audio emotion analysis result for an audio segment.

    Attributes:
        emotions: Scores for each detected emotion.
        primary_emotion: The dominant emotion by score.
        confidence: Overall analysis confidence (0.0 to 1.0).
        model_name: Identifier of the model used for analysis.
    """

    emotions: list[AudioEmotionScore]
    primary_emotion: str
    confidence: float
    model_name: str


@runtime_checkable
class AudioEmotionAnalyzer(Protocol):
    """Protocol for speech emotion recognition engines.

    Implementations wrap a specific audio classification model
    (e.g., wav2vec2-based SER) and provide a unified async interface.
    """

    async def initialize(self) -> None:
        """Load the model into memory and prepare for inference."""
        ...

    async def analyze_audio(
        self, audio: np.ndarray, sample_rate: int = 16000
    ) -> AudioEmotionResult:
        """Analyze emotions from raw audio.

        Args:
            audio: Audio data as float32 mono PCM samples.
            sample_rate: Sample rate of the audio (default 16kHz).

        Returns:
            Audio emotion result with emotion scores.
        """
        ...

    async def shutdown(self) -> None:
        """Unload the model and release resources."""
        ...

    def is_ready(self) -> bool:
        """Check whether the analyzer is initialized and ready.

        Returns:
            True if the analyzer is ready to process audio.
        """
        ...
