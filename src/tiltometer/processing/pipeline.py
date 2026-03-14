"""Async audio processing pipeline: source -> normalize -> VAD -> segments.

Wires together audio source, normalizer, and VAD components into a
single async pipeline that yields complete speech segments with metadata.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from tiltometer.processing.normalizer import normalize_chunk
from tiltometer.processing.vad import SileroVAD

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from tiltometer.config import TiltometerSettings
    from tiltometer.sources.base import AudioChunkMeta, AudioSource


class AudioPipeline:
    """Async pipeline: AudioSource -> normalize -> VAD -> speech segments.

    Iterates audio streams from a source, normalizes chunks, feeds to VAD,
    and yields complete speech segments with metadata.

    Args:
        source: Audio source providing streams of audio chunks.
        settings: Application settings for VAD configuration.
        on_audio_activity: Optional async callback invoked per chunk with
            audio activity data (rms_level, is_speech, speaker_id, timestamp).
    """

    def __init__(
        self,
        source: AudioSource,
        settings: TiltometerSettings,
        *,
        on_audio_activity: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self._source = source
        self._normalizer = normalize_chunk
        self._vad = SileroVAD(settings)
        self._running = False
        self._on_audio_activity = on_audio_activity

    async def start(self) -> None:
        """Initialize VAD model and connect to audio source."""
        self._vad.initialize()
        await self._source.connect()
        self._running = True

    async def stop(self) -> None:
        """Disconnect audio source and stop processing."""
        self._running = False
        await self._source.disconnect()

    async def run(
        self,
    ) -> AsyncIterator[tuple[np.ndarray, AudioChunkMeta]]:
        """Process audio streams and yield speech segments with metadata.

        Iterates all streams from the audio source, normalizes each chunk,
        feeds normalized audio through VAD, and yields completed speech
        segments.

        Yields:
            Tuples of (speech_segment, metadata) where speech_segment is
            a float32 numpy array of a complete utterance.
        """
        streams = await self._source.get_streams()
        for stream in streams:
            stream_meta: AudioChunkMeta | None = None
            async for chunk, meta in stream:
                if not self._running:
                    return
                stream_meta = meta
                normalized = self._normalizer(chunk)
                segments = self._vad.feed(normalized.data, normalized.sample_rate)
                if self._on_audio_activity is not None:
                    rms = float(np.sqrt(np.mean(normalized.data**2)))
                    await self._on_audio_activity(
                        {
                            "speaker_id": meta.speaker_id or "unknown",
                            "rms_level": rms,
                            "is_speech": self._vad.is_speaking,
                            "timestamp": time.time(),
                        }
                    )
                for segment in segments:
                    yield segment, meta
            # Flush remaining speech at end of stream
            if stream_meta is not None:
                for segment in self._vad.flush():
                    yield segment, stream_meta
            # Reset VAD state between streams
            self._vad.reset()

    @property
    def running(self) -> bool:
        """Whether the pipeline is currently running.

        Returns:
            True if the pipeline has been started and not stopped.
        """
        return self._running
