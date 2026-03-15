"""TranscriptionWorker — queue-based worker for transcription dispatch."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import numpy as np

    from tiltometer.sources.base import AudioChunkMeta
    from tiltometer.transcription.protocol import (
        TranscriptionEngine,
        TranscriptionResult,
    )

logger = logging.getLogger(__name__)


class TranscriptionWorker:
    """Queue-based worker that dispatches audio to a TranscriptionEngine.

    Receives audio segments via an asyncio queue and processes them
    sequentially through the transcription engine. Results are delivered
    via an async callback.
    """

    def __init__(
        self,
        engine: TranscriptionEngine,
        on_result: (
            Callable[
                [TranscriptionResult, AudioChunkMeta, np.ndarray],
                Coroutine[Any, Any, None],
            ]
            | None
        ) = None,
    ) -> None:
        self._engine = engine
        self._on_result = on_result
        self._queue: asyncio.Queue[tuple[np.ndarray, AudioChunkMeta] | None] = (
            asyncio.Queue()
        )
        self._running = False
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the worker consumer loop."""
        self._running = True
        self._task = asyncio.create_task(self._consume())
        logger.info("Transcription worker started")

    async def stop(self) -> None:
        """Signal stop and drain remaining items."""
        self._running = False
        await self._queue.put(None)  # sentinel
        if self._task:
            await self._task
        logger.info("Transcription worker stopped")

    async def submit(self, audio: np.ndarray, meta: AudioChunkMeta) -> None:
        """Submit an audio segment for transcription.

        Args:
            audio: Audio data as float32 mono PCM samples.
            meta: Metadata for the audio chunk (speaker, source, etc.).
        """
        await self._queue.put((audio, meta))

    async def _consume(self) -> None:
        """Consumer loop: pop items, transcribe, deliver results."""
        while True:
            item = await self._queue.get()
            if item is None:
                break
            audio, meta = item
            try:
                result = await self._engine.transcribe(audio)
                if self._on_result and result.text.strip():
                    await self._on_result(result, meta, audio)
            except Exception:
                logger.exception(
                    "Transcription failed for speaker %s",
                    meta.speaker_id,
                )
