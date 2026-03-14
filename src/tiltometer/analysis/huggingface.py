"""HuggingFaceAnalyzer — SentimentAnalyzer implementation using transformers."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings

from tiltometer.analysis.emotion_mapping import (
    compute_arousal,
    compute_valence,
    map_emotions,
)
from tiltometer.analysis.protocol import SentimentResult

logger = logging.getLogger(__name__)


class HuggingFaceAnalyzer:
    """SentimentAnalyzer implementation using HuggingFace transformers.

    Uses the SamLowe/roberta-base-go_emotions model for multi-label
    emotion classification. Runs inference on CPU via run_in_executor
    to avoid blocking the async event loop.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        self._model_name = settings.sentiment_model_name
        self._device = settings.sentiment_device
        self._pipeline: Any = None
        self._ready = False

    async def initialize(self) -> None:
        """Load the HuggingFace pipeline."""
        loop = asyncio.get_event_loop()
        self._pipeline = await loop.run_in_executor(None, self._create_pipeline)
        self._ready = True
        logger.info(
            "Loaded HuggingFace sentiment model: %s on %s",
            self._model_name,
            self._device,
        )

    def _create_pipeline(self) -> Any:
        """Create the HuggingFace pipeline (runs in executor thread)."""
        from transformers import pipeline

        device_arg = -1 if self._device == "cpu" else self._device
        return pipeline(
            "text-classification",
            model=self._model_name,
            top_k=None,
            device=device_arg,
        )

    async def analyze(self, text: str) -> SentimentResult:
        """Classify emotions in text.

        Args:
            text: The text to analyze.

        Returns:
            Sentiment result with emotion scores and derived metrics.

        Raises:
            RuntimeError: If the analyzer has not been initialized.
        """
        if not self._ready or self._pipeline is None:
            raise RuntimeError("Analyzer not initialized")

        loop = asyncio.get_event_loop()
        raw_output = await loop.run_in_executor(None, self._pipeline, text)

        # raw_output is a list of [{"label": str, "score": float}, ...]
        raw_scores: dict[str, float] = {}
        results_list: list[dict[str, Any]] = raw_output[0] if raw_output else []
        for item in results_list:
            raw_scores[item["label"]] = item["score"]

        emotions = map_emotions(raw_scores)
        valence = compute_valence(emotions)
        arousal = compute_arousal(emotions)
        primary = max(emotions, key=lambda e: e.score)
        confidence = max(raw_scores.values()) if raw_scores else 0.0

        return SentimentResult(
            text=text,
            emotions=emotions,
            valence=valence,
            arousal=arousal,
            primary_emotion=primary.emotion,
            confidence=confidence,
            model_name=self._model_name,
        )

    async def shutdown(self) -> None:
        """Unload the model and release resources."""
        self._pipeline = None
        self._ready = False
        logger.info("Shut down HuggingFace analyzer")

    def is_ready(self) -> bool:
        """Check whether the analyzer is initialized and ready.

        Returns:
            True if the analyzer is ready to process text.
        """
        return self._ready
