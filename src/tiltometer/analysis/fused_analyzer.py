"""FusedAnalyzer — blends text sentiment and audio emotion results."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from tiltometer.analysis.emotion_mapping import (
    TARGET_EMOTIONS,
    compute_arousal,
    compute_valence,
)
from tiltometer.analysis.protocol import EmotionScore, SentimentResult
from tiltometer.analysis.ser_emotion_mapping import map_ser_emotions

if TYPE_CHECKING:
    import numpy as np

    from tiltometer.analysis.huggingface import HuggingFaceAnalyzer
    from tiltometer.analysis.ser_wav2vec2 import Wav2Vec2EmotionAnalyzer

logger = logging.getLogger(__name__)


class FusedAnalyzer:
    """Composite analyzer that fuses text and audio emotion analysis.

    Runs both analyzers concurrently and blends their results using
    a configurable alpha weight.

    Args:
        text_analyzer: Text-based sentiment analyzer (GoEmotions).
        audio_analyzer: Audio-based emotion analyzer (wav2vec2 SER).
        alpha: Fusion weight. 0.0 = audio-only, 1.0 = text-only.
    """

    def __init__(
        self,
        text_analyzer: HuggingFaceAnalyzer,
        audio_analyzer: Wav2Vec2EmotionAnalyzer,
        alpha: float = 0.6,
    ) -> None:
        self._text_analyzer = text_analyzer
        self._audio_analyzer = audio_analyzer
        self._alpha = alpha

    async def initialize(self) -> None:
        """Initialize both underlying analyzers."""
        await self._text_analyzer.initialize()
        await self._audio_analyzer.initialize()

    async def analyze(self, text: str, audio: np.ndarray) -> SentimentResult:
        """Run both analyzers concurrently and fuse results.

        Args:
            text: Transcribed text to analyze.
            audio: Raw audio data as float32 mono 16kHz PCM.

        Returns:
            Fused SentimentResult with blended emotion scores.
        """
        text_result, audio_result = await asyncio.gather(
            self._text_analyzer.analyze(text),
            self._audio_analyzer.analyze_audio(audio),
        )

        # Build score dicts for blending
        text_scores = {e.emotion: e.score for e in text_result.emotions}
        audio_raw_scores = {e.emotion: e.score for e in audio_result.emotions}
        audio_mapped = map_ser_emotions(audio_raw_scores)
        audio_scores = {e.emotion: e.score for e in audio_mapped}

        # Blend: fused = alpha * text + (1-alpha) * audio
        alpha = self._alpha
        fused_emotions: list[EmotionScore] = []
        for target in TARGET_EMOTIONS:
            t_score = text_scores.get(target, 0.0)
            a_score = audio_scores.get(target, 0.0)
            blended = alpha * t_score + (1.0 - alpha) * a_score
            fused_emotions.append(
                EmotionScore(emotion=target, score=min(max(blended, 0.0), 1.0))
            )

        valence = compute_valence(fused_emotions)
        arousal = compute_arousal(fused_emotions)
        primary = max(fused_emotions, key=lambda e: e.score)

        return SentimentResult(
            text=text,
            emotions=fused_emotions,
            valence=valence,
            arousal=arousal,
            primary_emotion=primary.emotion,
            confidence=max(e.score for e in fused_emotions),
            model_name="fused:go_emotions+wav2vec2-ser",
        )

    async def shutdown(self) -> None:
        """Shut down both underlying analyzers."""
        await self._text_analyzer.shutdown()
        await self._audio_analyzer.shutdown()

    def is_ready(self) -> bool:
        """Check whether both analyzers are ready.

        Returns:
            True if both analyzers are initialized and ready.
        """
        return self._text_analyzer.is_ready() and self._audio_analyzer.is_ready()
