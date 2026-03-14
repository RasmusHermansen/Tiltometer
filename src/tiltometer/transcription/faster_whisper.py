"""FasterWhisperEngine — TranscriptionEngine implementation using faster-whisper."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from tiltometer.config import TiltometerSettings

from tiltometer.transcription.protocol import TranscriptionResult, WordTiming

logger = logging.getLogger(__name__)


class FasterWhisperEngine:
    """TranscriptionEngine implementation using faster-whisper.

    Wraps the faster-whisper CTranslate2 backend for GPU-accelerated
    speech-to-text inference. Runs model inference in a thread pool
    executor to avoid blocking the async event loop.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        self._model_size = settings.whisper_model_size
        self._device = settings.whisper_device
        self._compute_type = settings.whisper_compute_type
        self._model: Any = None  # faster_whisper.WhisperModel
        self._ready = False

    async def initialize(self) -> None:
        """Load the faster-whisper model."""
        from faster_whisper import WhisperModel

        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(
            None,
            lambda: WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            ),
        )
        self._ready = True
        logger.info(
            "Loaded faster-whisper model: %s on %s",
            self._model_size,
            self._device,
        )

    async def transcribe(
        self, chunk: np.ndarray, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """Transcribe audio via faster-whisper in executor thread.

        Args:
            chunk: Audio data as float32 mono PCM samples.
            sample_rate: Sample rate of the audio in Hz.

        Returns:
            Transcription result with text, timing, and confidence.

        Raises:
            RuntimeError: If the engine has not been initialized.
        """
        if not self._ready or self._model is None:
            raise RuntimeError("Engine not initialized")

        loop = asyncio.get_event_loop()
        segments, info = await loop.run_in_executor(
            None,
            lambda: self._model.transcribe(
                chunk,
                beam_size=1,
                condition_on_previous_text=False,
                vad_filter=False,
            ),
        )

        # Materialize segments (generator)
        segment_list = await loop.run_in_executor(None, list, segments)

        text = " ".join(s.text.strip() for s in segment_list)
        words: list[WordTiming] = []
        for seg in segment_list:
            if seg.words:
                for w in seg.words:
                    words.append(
                        WordTiming(
                            word=w.word,
                            start=w.start,
                            end=w.end,
                            confidence=(
                                w.probability if hasattr(w, "probability") else 0.0
                            ),
                        )
                    )

        duration = chunk.shape[0] / sample_rate
        avg_logprob = sum(s.avg_log_prob for s in segment_list) / max(
            len(segment_list), 1
        )
        # Convert log probability to 0-1 confidence
        confidence = math.exp(avg_logprob) if segment_list else 0.0

        return TranscriptionResult(
            text=text,
            language=info.language,
            duration_s=duration,
            words=words if words else None,
            confidence=min(max(confidence, 0.0), 1.0),
        )

    async def shutdown(self) -> None:
        """Unload the model and release resources."""
        self._model = None
        self._ready = False
        logger.info("Shut down faster-whisper engine")

    def is_ready(self) -> bool:
        """Check whether the engine is initialized and ready.

        Returns:
            True if the engine is ready to transcribe.
        """
        return self._ready
