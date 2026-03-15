"""Wav2Vec2EmotionAnalyzer — AudioEmotionAnalyzer using wav2vec2-XLSR SER."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from tiltometer.config import TiltometerSettings

from tiltometer.analysis.ser_protocol import AudioEmotionResult, AudioEmotionScore

logger = logging.getLogger(__name__)


class Wav2Vec2EmotionAnalyzer:
    """AudioEmotionAnalyzer implementation using wav2vec2-XLSR SER.

    Uses an audio-classification pipeline from HuggingFace for speech
    emotion recognition. Runs inference on CPU via run_in_executor
    to avoid blocking the async event loop.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        self._model_name = settings.ser_model_name
        self._device = settings.ser_device
        self._pipeline: Any = None
        self._ready = False

    async def initialize(self) -> None:
        """Load the HuggingFace audio-classification pipeline."""
        loop = asyncio.get_event_loop()
        self._pipeline = await loop.run_in_executor(None, self._create_pipeline)
        self._ready = True
        logger.info(
            "Loaded SER model: %s on %s",
            self._model_name,
            self._device,
        )

    def _create_pipeline(self) -> Any:
        """Create the HuggingFace audio-classification pipeline (runs in executor)."""
        from transformers import pipeline

        device_arg = -1 if self._device == "cpu" else self._device
        return pipeline(
            "audio-classification",
            model=self._model_name,
            top_k=None,
            device=device_arg,
        )

    async def analyze_audio(
        self, audio: np.ndarray, sample_rate: int = 16000
    ) -> AudioEmotionResult:
        """Classify emotions from raw audio.

        Args:
            audio: Audio data as float32 mono PCM samples.
            sample_rate: Sample rate of the audio (default 16kHz).

        Returns:
            Audio emotion result with emotion scores.

        Raises:
            RuntimeError: If the analyzer has not been initialized.
        """
        if not self._ready or self._pipeline is None:
            raise RuntimeError("SER analyzer not initialized")

        loop = asyncio.get_event_loop()

        # HuggingFace audio-classification expects a dict with raw audio
        input_data = {"raw": audio, "sampling_rate": sample_rate}
        raw_output = await loop.run_in_executor(None, self._pipeline, input_data)

        # raw_output is a list of [{"label": str, "score": float}, ...]
        emotions: list[AudioEmotionScore] = []
        for item in raw_output:
            emotions.append(
                AudioEmotionScore(emotion=item["label"], score=item["score"])
            )

        primary = max(emotions, key=lambda e: e.score) if emotions else None
        confidence = primary.score if primary else 0.0

        return AudioEmotionResult(
            emotions=emotions,
            primary_emotion=primary.emotion if primary else "neutral",
            confidence=confidence,
            model_name=self._model_name,
        )

    async def shutdown(self) -> None:
        """Unload the model and release resources."""
        self._pipeline = None
        self._ready = False
        logger.info("Shut down SER analyzer")

    def is_ready(self) -> bool:
        """Check whether the analyzer is initialized and ready.

        Returns:
            True if the analyzer is ready to process audio.
        """
        return self._ready
