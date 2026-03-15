"""Tests for TranscriptionWorker queue-based transcription dispatch."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tiltometer.sources.base import AudioChunkMeta
from tiltometer.transcription.protocol import TranscriptionResult
from tiltometer.transcription.worker import TranscriptionWorker


@pytest.fixture
def meta() -> AudioChunkMeta:
    """Sample audio chunk metadata."""
    return AudioChunkMeta(
        speaker_id="user-123",
        speaker_name="Alice",
        channel="general",
        source_type="discord",
    )


@pytest.fixture
def audio_chunk() -> np.ndarray:
    """One second of silence at 16kHz."""
    return np.zeros(16000, dtype=np.float32)


@pytest.fixture
def transcription_result() -> TranscriptionResult:
    """Sample transcription result."""
    return TranscriptionResult(
        text="hello world",
        language="en",
        duration_s=1.0,
        words=None,
        confidence=0.9,
    )


@pytest.fixture
def mock_engine(transcription_result: TranscriptionResult) -> MagicMock:
    """Mock TranscriptionEngine that returns a fixed result."""
    engine = MagicMock()
    engine.transcribe = AsyncMock(return_value=transcription_result)
    return engine


class TestTranscriptionWorker:
    """Tests for the TranscriptionWorker class."""

    async def test_submit_and_consume(
        self,
        mock_engine: MagicMock,
        audio_chunk: np.ndarray,
        meta: AudioChunkMeta,
    ) -> None:
        """Submitted audio is transcribed by the engine."""
        worker = TranscriptionWorker(mock_engine)
        await worker.start()

        await worker.submit(audio_chunk, meta)
        await worker.stop()

        mock_engine.transcribe.assert_called_once()
        call_args = mock_engine.transcribe.call_args
        np.testing.assert_array_equal(call_args[0][0], audio_chunk)

    async def test_result_callback(
        self,
        mock_engine: MagicMock,
        audio_chunk: np.ndarray,
        meta: AudioChunkMeta,
        transcription_result: TranscriptionResult,
    ) -> None:
        """on_result callback receives TranscriptionResult and meta."""
        callback = AsyncMock()
        worker = TranscriptionWorker(mock_engine, on_result=callback)
        await worker.start()

        await worker.submit(audio_chunk, meta)
        await worker.stop()

        callback.assert_called_once_with(transcription_result, meta, audio_chunk)

    async def test_empty_text_not_forwarded(
        self,
        audio_chunk: np.ndarray,
        meta: AudioChunkMeta,
    ) -> None:
        """Empty transcription results are not forwarded to callback."""
        empty_result = TranscriptionResult(
            text="   ",
            language="en",
            duration_s=1.0,
            words=None,
            confidence=0.0,
        )
        engine = MagicMock()
        engine.transcribe = AsyncMock(return_value=empty_result)

        callback = AsyncMock()
        worker = TranscriptionWorker(engine, on_result=callback)
        await worker.start()

        await worker.submit(audio_chunk, meta)
        await worker.stop()

        callback.assert_not_called()

    async def test_stop_drains_queue(
        self,
        mock_engine: MagicMock,
        audio_chunk: np.ndarray,
        meta: AudioChunkMeta,
    ) -> None:
        """stop() processes remaining items before stopping."""
        callback = AsyncMock()
        worker = TranscriptionWorker(mock_engine, on_result=callback)
        await worker.start()

        # Submit multiple items
        await worker.submit(audio_chunk, meta)
        await worker.submit(audio_chunk, meta)
        await worker.stop()

        assert callback.call_count == 2

    async def test_error_handling(
        self,
        audio_chunk: np.ndarray,
        meta: AudioChunkMeta,
    ) -> None:
        """Transcription errors are logged but don't crash the worker."""
        engine = MagicMock()
        engine.transcribe = AsyncMock(side_effect=RuntimeError("GPU out of memory"))

        callback = AsyncMock()
        worker = TranscriptionWorker(engine, on_result=callback)
        await worker.start()

        await worker.submit(audio_chunk, meta)
        await worker.stop()

        # Callback should not be called due to error
        callback.assert_not_called()
        # Worker should still stop cleanly (no exception raised)

    async def test_no_callback(
        self,
        mock_engine: MagicMock,
        audio_chunk: np.ndarray,
        meta: AudioChunkMeta,
    ) -> None:
        """Worker works without a callback (on_result=None)."""
        worker = TranscriptionWorker(mock_engine, on_result=None)
        await worker.start()

        await worker.submit(audio_chunk, meta)
        await worker.stop()

        # Engine should still be called
        mock_engine.transcribe.assert_called_once()
