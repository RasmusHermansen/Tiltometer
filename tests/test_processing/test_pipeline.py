"""Tests for the AudioPipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from tiltometer.config import TiltometerSettings
from tiltometer.processing.pipeline import AudioPipeline
from tiltometer.sources.base import AudioChunk, AudioChunkMeta

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class _MockStream:
    """Mock audio stream yielding pre-defined chunks."""

    def __init__(self, chunks: list[tuple[AudioChunk, AudioChunkMeta]]) -> None:
        self._chunks = chunks

    def __aiter__(
        self,
    ) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        return self._generate()

    async def _generate(
        self,
    ) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        for chunk, meta in self._chunks:
            yield chunk, meta


def _make_mock_source(
    chunks: list[tuple[AudioChunk, AudioChunkMeta]] | None = None,
) -> MagicMock:
    """Create a mock AudioSource with a single stream of chunks."""
    source = MagicMock()
    source.connect = AsyncMock()
    source.disconnect = AsyncMock()
    source.is_connected = MagicMock(return_value=True)
    source.set_speaker_name = MagicMock()

    if chunks is None:
        chunks = []

    stream = _MockStream(chunks)
    source.get_streams = AsyncMock(return_value=[stream])
    return source


def _make_chunk(
    n_samples: int = 1600,
    sample_rate: int = 16000,
    timestamp: float = 0.0,
) -> tuple[AudioChunk, AudioChunkMeta]:
    """Create a test audio chunk with metadata."""
    data = np.random.randn(n_samples).astype(np.float32) * 0.1
    chunk = AudioChunk(data=data, timestamp=timestamp, sample_rate=sample_rate)
    meta = AudioChunkMeta(
        speaker_id="user1",
        speaker_name="Alice",
        channel=None,
        source_type="file",
    )
    return chunk, meta


class TestAudioPipeline:
    """Tests for the AudioPipeline."""

    async def test_pipeline_start_stop(self) -> None:
        """start() connects source and initializes VAD, stop() disconnects."""
        source = _make_mock_source()
        settings = TiltometerSettings()
        pipeline = AudioPipeline(source, settings)

        with patch.object(pipeline._vad, "initialize") as mock_init:
            await pipeline.start()
            mock_init.assert_called_once()

        source.connect.assert_called_once()
        assert pipeline.running is True

        await pipeline.stop()
        source.disconnect.assert_called_once()
        assert pipeline.running is False

    async def test_pipeline_processes_chunks(self) -> None:
        """Chunks flow through normalize -> VAD -> output."""
        chunks = [_make_chunk(timestamp=i * 0.1) for i in range(5)]
        source = _make_mock_source(chunks)
        settings = TiltometerSettings()
        pipeline = AudioPipeline(source, settings)

        # Mock VAD to return a segment for each feed call
        segment = np.zeros(1600, dtype=np.float32)
        with (
            patch.object(pipeline._vad, "feed", return_value=[segment]) as mock_feed,
            patch.object(pipeline._vad, "flush", return_value=[]),
        ):
            pipeline._running = True
            results = []
            async for seg, meta in pipeline.run():
                results.append((seg, meta))

        # Should have produced segments (one per chunk from mock)
        assert len(results) == 5
        for seg, meta in results:
            assert isinstance(seg, np.ndarray)
            assert meta.speaker_id == "user1"

        # VAD.feed should have been called for each chunk
        assert mock_feed.call_count == 5

    async def test_pipeline_flushes_on_stream_end(self) -> None:
        """VAD flush is called at the end of each stream."""
        chunks = [_make_chunk()]
        source = _make_mock_source(chunks)
        settings = TiltometerSettings()
        pipeline = AudioPipeline(source, settings)

        flush_segment = np.zeros(800, dtype=np.float32)
        with (
            patch.object(pipeline._vad, "feed", return_value=[]),
            patch.object(
                pipeline._vad, "flush", return_value=[flush_segment]
            ) as mock_flush,
            patch.object(pipeline._vad, "reset"),
        ):
            pipeline._running = True
            results = []
            async for seg, meta in pipeline.run():
                results.append((seg, meta))

        mock_flush.assert_called_once()
        assert len(results) == 1
        np.testing.assert_array_equal(results[0][0], flush_segment)

    async def test_pipeline_empty_stream_no_error(self) -> None:
        """Empty stream (zero chunks) does not raise NameError on flush."""
        source = _make_mock_source([])
        settings = TiltometerSettings()
        pipeline = AudioPipeline(source, settings)

        with (
            patch.object(pipeline._vad, "flush", return_value=[]) as mock_flush,
            patch.object(pipeline._vad, "reset") as mock_reset,
        ):
            pipeline._running = True
            results = []
            async for seg, meta in pipeline.run():
                results.append((seg, meta))

        assert results == []
        # flush should NOT be called when stream had no chunks
        mock_flush.assert_not_called()
        # reset should still be called to clean up VAD state
        mock_reset.assert_called_once()

    async def test_audio_activity_callback_called(self) -> None:
        """on_audio_activity callback is invoked per chunk with correct data."""
        chunks = [_make_chunk(timestamp=i * 0.1) for i in range(3)]
        source = _make_mock_source(chunks)
        settings = TiltometerSettings()

        activity_events: list[dict[str, object]] = []

        async def on_activity(data: dict[str, object]) -> None:
            activity_events.append(data)

        pipeline = AudioPipeline(source, settings, on_audio_activity=on_activity)

        with (
            patch.object(pipeline._vad, "feed", return_value=[]),
            patch.object(pipeline._vad, "flush", return_value=[]),
            patch.object(pipeline._vad, "reset"),
        ):
            # Patch is_speaking property on the instance's VAD
            type(pipeline._vad).is_speaking = property(lambda self: True)
            pipeline._running = True
            async for _ in pipeline.run():
                pass

        assert len(activity_events) == 3
        for evt in activity_events:
            assert "rms_level" in evt
            assert "is_speech" in evt
            assert "speaker_id" in evt
            assert "timestamp" in evt
            assert evt["speaker_id"] == "user1"
            assert evt["is_speech"] is True
            assert isinstance(evt["rms_level"], float)

    async def test_pipeline_normalizes_chunks(self) -> None:
        """Pipeline applies normalization to each chunk."""
        # Create a 48kHz chunk that needs resampling
        chunk_48k, meta = _make_chunk(n_samples=4800, sample_rate=48000)
        source = _make_mock_source([(chunk_48k, meta)])
        settings = TiltometerSettings()
        pipeline = AudioPipeline(source, settings)

        fed_rates: list[int] = []

        def capture_feed(
            samples: np.ndarray, sample_rate: int = 16000
        ) -> list[np.ndarray]:
            fed_rates.append(sample_rate)
            return []

        with (
            patch.object(pipeline._vad, "feed", side_effect=capture_feed),
            patch.object(pipeline._vad, "flush", return_value=[]),
            patch.object(pipeline._vad, "reset"),
        ):
            pipeline._running = True
            async for _ in pipeline.run():
                pass

        # VAD should have received 16kHz data (normalized from 48kHz)
        assert all(r == 16000 for r in fed_rates)
