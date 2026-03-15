"""FasterWhisperEngine — TranscriptionEngine implementation using faster-whisper."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from tiltometer.config import TiltometerSettings

from tiltometer.transcription.protocol import TranscriptionResult, WordTiming

logger = logging.getLogger(__name__)

# Post-processing filter thresholds
_NO_SPEECH_THRESHOLD = 0.6
_COMPRESSION_RATIO_THRESHOLD = 2.4
_AVG_LOGPROB_THRESHOLD = -1.0
_MIN_TEXT_LENGTH = 2
_REPETITION_COUNT = 3


def _has_repeated_phrases(text: str, threshold: int = _REPETITION_COUNT) -> bool:
    """Detect text with repeated phrases (hallucination indicator).

    Args:
        text: Text to check for repetitions.
        threshold: Number of repetitions to trigger filtering.

    Returns:
        True if repeated phrases are detected.
    """
    words = text.split()
    if len(words) < threshold:
        return False
    # Check for repeated n-grams (1-4 words)
    for n in range(1, min(5, len(words) // threshold + 1)):
        for i in range(len(words) - n * threshold + 1):
            phrase = " ".join(words[i : i + n])
            pattern = re.escape(phrase)
            matches = re.findall(pattern, text)
            if len(matches) >= threshold:
                return True
    return False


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
        self._language = settings.whisper_language
        self._beam_size = settings.whisper_beam_size
        self._initial_prompt = settings.whisper_initial_prompt
        self._condition_on_previous_text = settings.whisper_condition_on_previous_text
        self._word_timestamps = settings.whisper_word_timestamps
        self._repetition_penalty = settings.whisper_repetition_penalty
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

        transcribe_kwargs: dict[str, Any] = {
            "beam_size": self._beam_size,
            "condition_on_previous_text": self._condition_on_previous_text,
            "vad_filter": False,
            "word_timestamps": self._word_timestamps,
            "repetition_penalty": self._repetition_penalty,
        }
        if self._language is not None:
            transcribe_kwargs["language"] = self._language
        if self._initial_prompt is not None:
            transcribe_kwargs["initial_prompt"] = self._initial_prompt

        loop = asyncio.get_event_loop()
        segments, info = await loop.run_in_executor(
            None,
            lambda: self._model.transcribe(chunk, **transcribe_kwargs),
        )

        # Materialize segments (generator)
        segment_list = await loop.run_in_executor(None, list, segments)

        # Language validation filter
        detected_lang = getattr(info, "language", None)
        lang_prob = getattr(info, "language_probability", 1.0)

        if self._language is not None and detected_lang != self._language:
            logger.debug(
                "Filtered: forced language %s but detected %s (prob=%.2f)",
                self._language,
                detected_lang,
                lang_prob,
            )
            return TranscriptionResult(
                text="",
                language=detected_lang or "",
                duration_s=chunk.shape[0] / sample_rate,
                words=None,
                confidence=0.0,
            )

        if self._language is None and lang_prob < 0.5:
            logger.debug(
                "Filtered: auto-detect confidence too low (language=%s, prob=%.2f)",
                detected_lang,
                lang_prob,
            )
            return TranscriptionResult(
                text="",
                language=detected_lang or "",
                duration_s=chunk.shape[0] / sample_rate,
                words=None,
                confidence=0.0,
            )

        # Post-processing: filter low-quality segments
        filtered_segments = []
        for seg in segment_list:
            no_speech = getattr(seg, "no_speech_prob", 0.0)
            compression = getattr(seg, "compression_ratio", 0.0)

            if no_speech > _NO_SPEECH_THRESHOLD:
                logger.debug(
                    "Filtered segment (no_speech_prob=%.2f): %s",
                    no_speech,
                    seg.text,
                )
                continue
            if compression > _COMPRESSION_RATIO_THRESHOLD:
                logger.debug(
                    "Filtered segment (compression_ratio=%.2f): %s",
                    compression,
                    seg.text,
                )
                continue
            if seg.avg_logprob < _AVG_LOGPROB_THRESHOLD:
                logger.debug(
                    "Filtered segment (avg_logprob=%.2f): %s",
                    seg.avg_logprob,
                    seg.text,
                )
                continue
            filtered_segments.append(seg)

        text = " ".join(s.text.strip() for s in filtered_segments)

        # Repetition filter on combined text
        if _has_repeated_phrases(text):
            logger.debug("Filtered entire result (repeated phrases): %s", text)
            text = ""

        # Min-length filter
        if len(text) < _MIN_TEXT_LENGTH:
            return TranscriptionResult(
                text="",
                language=info.language,
                duration_s=chunk.shape[0] / sample_rate,
                words=None,
                confidence=0.0,
            )

        words: list[WordTiming] = []
        for seg in filtered_segments:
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
        avg_logprob = sum(s.avg_logprob for s in filtered_segments) / max(
            len(filtered_segments), 1
        )
        # Convert log probability to 0-1 confidence
        confidence = math.exp(avg_logprob) if filtered_segments else 0.0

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
