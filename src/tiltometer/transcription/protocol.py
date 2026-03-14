"""Transcription engine protocol and result data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class WordTiming:
    """Timing information for a single transcribed word.

    Attributes:
        word: The transcribed word.
        start: Start time in seconds from chunk start.
        end: End time in seconds from chunk start.
        confidence: Recognition confidence score (0.0 to 1.0).
    """

    word: str
    start: float
    end: float
    confidence: float


@dataclass(frozen=True)
class TranscriptionResult:
    """Result of transcribing an audio segment.

    Attributes:
        text: Full transcribed text.
        language: Detected language as ISO 639-1 code.
        duration_s: Duration of the audio segment in seconds.
        words: Per-word timing information, if available.
        confidence: Overall transcription confidence (0.0 to 1.0).
    """

    text: str
    language: str
    duration_s: float
    words: list[WordTiming] | None
    confidence: float


@runtime_checkable
class TranscriptionEngine(Protocol):
    """Protocol for speech-to-text engines.

    Implementations wrap a specific STT backend (e.g., faster-whisper)
    and provide a unified async interface for the pipeline.
    """

    async def initialize(self) -> None:
        """Load the model into memory and prepare for inference."""
        ...

    async def transcribe(
        self, chunk: np.ndarray, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """Transcribe an audio chunk to text.

        Args:
            chunk: Audio data as float32 mono PCM samples.
            sample_rate: Sample rate of the audio in Hz.

        Returns:
            Transcription result with text, timing, and confidence.
        """
        ...

    async def shutdown(self) -> None:
        """Unload the model and release resources."""
        ...

    def is_ready(self) -> bool:
        """Check whether the engine is initialized and ready.

        Returns:
            True if the engine is ready to transcribe.
        """
        ...
