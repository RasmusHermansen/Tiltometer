"""Tests for the MicrophoneAudioSource and MicrophoneAudioStream."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import janus
import numpy as np
import pytest
import sounddevice as sd

from tiltometer.sources.base import (
    AudioChunk,
    AudioChunkMeta,
    AudioSource,
    AudioStream,
)
from tiltometer.sources.microphone import MicrophoneAudioSource, MicrophoneAudioStream


@pytest.fixture
def mock_device_info() -> dict[str, object]:
    """Fake sounddevice device info dict."""
    return {
        "name": "Test Microphone",
        "index": 0,
        "max_input_channels": 2,
        "max_output_channels": 0,
        "default_samplerate": 44100.0,
    }


class TestMicrophoneAudioSource:
    """Tests for MicrophoneAudioSource."""

    def test_creation(self) -> None:
        """MicrophoneAudioSource can be instantiated with defaults."""
        source = MicrophoneAudioSource()
        assert source._device is None
        assert source._speaker_id == "speaker_0"
        assert source._speaker_name is None
        assert source._channels == 1
        assert source._blocksize == 1024
        assert not source.is_connected()

    def test_creation_custom_params(self) -> None:
        """MicrophoneAudioSource accepts custom parameters."""
        source = MicrophoneAudioSource(
            device=3,
            speaker_id="alice",
            speaker_name="Alice",
            channels=2,
            blocksize=512,
        )
        assert source._device == 3
        assert source._speaker_id == "alice"
        assert source._speaker_name == "Alice"
        assert source._channels == 2
        assert source._blocksize == 512

    @patch("tiltometer.sources.microphone.sd")
    async def test_connect_sets_connected(
        self,
        mock_sd: MagicMock,
        mock_device_info: dict[str, object],
    ) -> None:
        """connect() queries device, creates stream, and sets connected."""
        mock_sd.query_devices.return_value = mock_device_info
        mock_sd.InputStream.return_value = MagicMock()

        source = MicrophoneAudioSource(device=0)
        await source.connect()

        assert source.is_connected()
        assert source._sample_rate == 44100
        mock_sd.query_devices.assert_called_once_with(0, "input")
        mock_sd.InputStream.assert_called_once()
        mock_sd.InputStream.return_value.start.assert_called_once()

    @patch("tiltometer.sources.microphone.sd")
    async def test_connect_twice_raises(
        self,
        mock_sd: MagicMock,
        mock_device_info: dict[str, object],
    ) -> None:
        """connect() raises RuntimeError if already connected."""
        mock_sd.query_devices.return_value = mock_device_info
        mock_sd.InputStream.return_value = MagicMock()

        source = MicrophoneAudioSource()
        await source.connect()

        with pytest.raises(RuntimeError, match="already connected"):
            await source.connect()

        await source.disconnect()

    @patch("tiltometer.sources.microphone.sd")
    async def test_disconnect_clears_state(
        self,
        mock_sd: MagicMock,
        mock_device_info: dict[str, object],
    ) -> None:
        """disconnect() stops stream, sends sentinel, clears state."""
        mock_sd.query_devices.return_value = mock_device_info
        mock_stream = MagicMock()
        mock_sd.InputStream.return_value = mock_stream

        source = MicrophoneAudioSource()
        await source.connect()
        assert source.is_connected()

        await source.disconnect()

        assert not source.is_connected()
        assert source._stream is None
        assert source._queue is None
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()

    async def test_disconnect_when_not_connected_is_noop(self) -> None:
        """disconnect() is safe to call when not connected."""
        source = MicrophoneAudioSource()
        await source.disconnect()  # Should not raise
        assert not source.is_connected()

    @patch("tiltometer.sources.microphone.sd")
    async def test_get_streams_returns_one_stream(
        self,
        mock_sd: MagicMock,
        mock_device_info: dict[str, object],
    ) -> None:
        """get_streams() returns a list with one MicrophoneAudioStream."""
        mock_sd.query_devices.return_value = mock_device_info
        mock_sd.InputStream.return_value = MagicMock()

        source = MicrophoneAudioSource(speaker_id="user1", speaker_name="Alice")
        await source.connect()

        streams = await source.get_streams()
        assert len(streams) == 1
        assert isinstance(streams[0], MicrophoneAudioStream)
        assert streams[0]._speaker_id == "user1"
        assert streams[0]._speaker_name == "Alice"
        assert streams[0]._sample_rate == 44100

        await source.disconnect()

    async def test_get_streams_not_connected_raises(self) -> None:
        """get_streams() raises RuntimeError when not connected."""
        source = MicrophoneAudioSource()
        with pytest.raises(RuntimeError, match="not connected"):
            await source.get_streams()

    @patch("tiltometer.sources.microphone.sd")
    async def test_get_streams_uses_speaker_name_mapping(
        self,
        mock_sd: MagicMock,
        mock_device_info: dict[str, object],
    ) -> None:
        """get_streams() uses set_speaker_name mapping over constructor name."""
        mock_sd.query_devices.return_value = mock_device_info
        mock_sd.InputStream.return_value = MagicMock()

        source = MicrophoneAudioSource(speaker_id="user1", speaker_name="Alice")
        source.set_speaker_name("user1", "Bob")
        await source.connect()

        streams = await source.get_streams()
        assert streams[0]._speaker_name == "Bob"

        await source.disconnect()

    def test_protocol_conformance(self) -> None:
        """MicrophoneAudioSource conforms to AudioSource protocol."""
        source = MicrophoneAudioSource()
        assert isinstance(source, AudioSource)

    def test_set_speaker_name(self) -> None:
        """set_speaker_name stores the name mapping."""
        source = MicrophoneAudioSource()
        source.set_speaker_name("user1", "Alice")
        assert source._speaker_names["user1"] == "Alice"

    @patch("tiltometer.sources.microphone.sd")
    def test_audio_callback_copies_data(
        self,
        mock_sd: MagicMock,
    ) -> None:
        """_audio_callback copies indata before queuing."""
        source = MicrophoneAudioSource()
        source._queue = janus.Queue()

        original = np.ones((1024, 1), dtype=np.float32)
        source._audio_callback(original, 1024, {}, sd.CallbackFlags())

        queued = source._queue.sync_q.get_nowait()
        # Queued data should equal original
        np.testing.assert_array_equal(queued, original)
        # But must be a copy (not the same object)
        assert queued is not original

        source._queue.close()

    @patch("tiltometer.sources.microphone.sd")
    def test_audio_callback_logs_overflow(
        self,
        mock_sd: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """_audio_callback logs a warning when status flags are set."""
        source = MicrophoneAudioSource()
        source._queue = janus.Queue()

        # Create a status with input overflow
        status = MagicMock()
        status.__bool__ = lambda self: True
        status.__str__ = lambda self: "input overflow"

        with caplog.at_level("WARNING"):
            source._audio_callback(
                np.zeros((1024, 1), dtype=np.float32), 1024, {}, status
            )

        assert "callback status" in caplog.text

        source._queue.close()

    @patch("tiltometer.sources.microphone.sd")
    async def test_device_not_found_raises(
        self,
        mock_sd: MagicMock,
    ) -> None:
        """connect() propagates PortAudioError for invalid device."""
        mock_sd.query_devices.side_effect = sd.PortAudioError(
            -9996, "", "Invalid device"
        )

        source = MicrophoneAudioSource(device=999)
        with pytest.raises(sd.PortAudioError):
            await source.connect()


class TestMicrophoneAudioStream:
    """Tests for MicrophoneAudioStream."""

    def test_protocol_conformance(self) -> None:
        """MicrophoneAudioStream conforms to AudioStream protocol."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()
        stream = MicrophoneAudioStream(
            speaker_id="user1", queue=queue.async_q, sample_rate=44100
        )
        assert isinstance(stream, AudioStream)
        queue.close()

    def test_aiter_returns_iterator(self) -> None:
        """__aiter__ returns an async iterator."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()
        stream = MicrophoneAudioStream(
            speaker_id="user1", queue=queue.async_q, sample_rate=44100
        )
        result = stream.__aiter__()
        assert hasattr(result, "__anext__")
        queue.close()

    async def test_stream_yields_chunks(self) -> None:
        """Async iteration yields correct (AudioChunk, AudioChunkMeta) tuples."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()

        stream = MicrophoneAudioStream(
            speaker_id="user1",
            queue=queue.async_q,
            sample_rate=44100,
            speaker_name="Alice",
        )

        # Put some audio data then sentinel
        data1 = np.random.default_rng(42).random(1024).astype(np.float32)
        data2 = np.random.default_rng(43).random(512).astype(np.float32)
        queue.sync_q.put(data1)
        queue.sync_q.put(data2)
        queue.sync_q.put(None)  # sentinel

        chunks: list[tuple[AudioChunk, AudioChunkMeta]] = []
        async for chunk, meta in stream:
            chunks.append((chunk, meta))

        assert len(chunks) == 2

        # First chunk
        c0, m0 = chunks[0]
        assert isinstance(c0, AudioChunk)
        assert isinstance(m0, AudioChunkMeta)
        np.testing.assert_array_equal(c0.data, data1)
        assert c0.sample_rate == 44100
        assert c0.timestamp == 0.0
        assert c0.data.dtype == np.float32
        assert m0.speaker_id == "user1"
        assert m0.speaker_name == "Alice"
        assert m0.channel is None
        assert m0.source_type == "microphone"

        # Second chunk
        c1, _m1 = chunks[1]
        np.testing.assert_array_equal(c1.data, data2)
        expected_ts = 1024 / 44100
        assert abs(c1.timestamp - expected_ts) < 1e-9

        queue.close()

    async def test_stream_mono_squeeze(self) -> None:
        """Stream squeezes (frames, 1) mono data to (frames,)."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()

        stream = MicrophoneAudioStream(
            speaker_id="user1", queue=queue.async_q, sample_rate=16000
        )

        # sounddevice returns (frames, channels) even for mono
        mono_2d = np.ones((512, 1), dtype=np.float32)
        queue.sync_q.put(mono_2d)
        queue.sync_q.put(None)

        chunks = []
        async for chunk, _ in stream:
            chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0].data.ndim == 1
        assert chunks[0].data.shape == (512,)

        queue.close()

    async def test_stream_stereo_passthrough(self) -> None:
        """Stream passes through stereo (frames, 2) data unchanged."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()

        stream = MicrophoneAudioStream(
            speaker_id="user1", queue=queue.async_q, sample_rate=48000
        )

        stereo = np.ones((256, 2), dtype=np.float32)
        queue.sync_q.put(stereo)
        queue.sync_q.put(None)

        chunks = []
        async for chunk, _ in stream:
            chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0].data.ndim == 2
        assert chunks[0].data.shape == (256, 2)

        queue.close()

    async def test_timestamp_increments(self) -> None:
        """Timestamp increments correctly across multiple chunks."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()

        stream = MicrophoneAudioStream(
            speaker_id="user1", queue=queue.async_q, sample_rate=16000
        )

        # 3 chunks of 1600 samples each = 0.1s each
        for _ in range(3):
            queue.sync_q.put(np.zeros(1600, dtype=np.float32))
        queue.sync_q.put(None)

        timestamps = []
        async for chunk, _ in stream:
            timestamps.append(chunk.timestamp)

        assert len(timestamps) == 3
        assert abs(timestamps[0] - 0.0) < 1e-9
        assert abs(timestamps[1] - 0.1) < 1e-9
        assert abs(timestamps[2] - 0.2) < 1e-9

        queue.close()

    async def test_stream_stops_on_sentinel(self) -> None:
        """Stream terminates cleanly when None sentinel is received."""
        queue: janus.Queue[np.ndarray | None] = janus.Queue()

        stream = MicrophoneAudioStream(
            speaker_id="user1", queue=queue.async_q, sample_rate=16000
        )

        queue.sync_q.put(None)  # immediate sentinel

        chunks = []
        async for chunk, _ in stream:
            chunks.append(chunk)

        assert len(chunks) == 0
        queue.close()
