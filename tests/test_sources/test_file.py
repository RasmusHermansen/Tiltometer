"""Tests for the FileAudioSource and FileAudioStream."""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from tiltometer.sources.base import (
    AudioChunk,
    AudioChunkMeta,
    AudioSource,
    AudioStream,
)
from tiltometer.sources.file import FileAudioSource, FileAudioStream


def _create_wav_file(
    path: Path,
    duration_s: float = 0.1,
    sample_rate: int = 16000,
    n_channels: int = 1,
) -> np.ndarray:
    """Create a test WAV file with a sine wave.

    Args:
        path: Path to write the WAV file.
        duration_s: Duration in seconds.
        sample_rate: Sample rate in Hz.
        n_channels: Number of audio channels.

    Returns:
        The float32 audio data written (mono).
    """
    n_samples = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n_samples, dtype=np.float32)
    # 440 Hz sine wave
    mono_data = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)

    # Convert to int16 for WAV file
    int16_data = (mono_data * 32767).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        if n_channels == 1:
            wf.writeframes(int16_data.tobytes())
        else:
            # Interleave channels (duplicate mono to all channels)
            interleaved = np.column_stack([int16_data] * n_channels).flatten()
            wf.writeframes(interleaved.tobytes())

    return mono_data


class TestFileAudioSource:
    """Tests for FileAudioSource."""

    def test_creation(self) -> None:
        """FileAudioSource can be instantiated with valid parameters."""
        source = FileAudioSource(
            file_path="/tmp/test.wav",
            speaker_id="user1",
            speaker_name="Alice",
        )
        assert source._file_path == Path("/tmp/test.wav")
        assert source._speaker_id == "user1"
        assert source._speaker_name == "Alice"
        assert not source.is_connected()

    async def test_connect_disconnect(self) -> None:
        """Connect loads audio data, disconnect releases it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav_file(wav_path, duration_s=0.05)

            source = FileAudioSource(file_path=wav_path)
            assert not source.is_connected()

            await source.connect()
            assert source.is_connected()
            assert source._audio_data is not None

            await source.disconnect()
            assert not source.is_connected()
            assert source._audio_data is None

    async def test_is_connected(self) -> None:
        """is_connected reflects the connection state correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav_file(wav_path)

            source = FileAudioSource(file_path=wav_path)
            assert source.is_connected() is False

            await source.connect()
            assert source.is_connected() is True

            await source.disconnect()
            assert source.is_connected() is False

    async def test_get_streams(self) -> None:
        """get_streams returns a list with one FileAudioStream."""
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav_file(wav_path)

            source = FileAudioSource(file_path=wav_path)
            await source.connect()

            streams = await source.get_streams()
            assert len(streams) == 1
            assert isinstance(streams[0], FileAudioStream)

            await source.disconnect()

    async def test_get_streams_not_connected(self) -> None:
        """get_streams raises RuntimeError when not connected."""
        source = FileAudioSource(file_path="/tmp/nonexistent.wav")
        with pytest.raises(RuntimeError, match="not connected"):
            await source.get_streams()

    async def test_stream_yields_chunks(self) -> None:
        """Async iteration yields AudioChunk and AudioChunkMeta tuples."""
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            expected_data = _create_wav_file(
                wav_path, duration_s=0.05, sample_rate=16000
            )

            source = FileAudioSource(
                file_path=wav_path,
                speaker_id="user1",
                speaker_name="Alice",
                chunk_duration_s=0.02,
            )
            await source.connect()

            streams = await source.get_streams()
            chunks: list[tuple[AudioChunk, AudioChunkMeta]] = []
            async for chunk, meta in streams[0]:
                chunks.append((chunk, meta))

            # Should have multiple chunks
            assert len(chunks) >= 2

            # Check first chunk
            first_chunk, first_meta = chunks[0]
            assert isinstance(first_chunk, AudioChunk)
            assert isinstance(first_meta, AudioChunkMeta)
            assert first_chunk.sample_rate == 16000
            assert first_chunk.timestamp == 0.0
            assert first_chunk.data.dtype == np.float32
            assert first_meta.speaker_id == "user1"
            assert first_meta.speaker_name == "Alice"
            assert first_meta.source_type == "file"
            assert first_meta.channel is None

            # Concatenated chunks should reconstruct the original audio
            all_data = np.concatenate([c.data for c, _ in chunks])
            # Tolerance for int16->float32 roundtrip
            np.testing.assert_allclose(all_data, expected_data, atol=1e-4)

            await source.disconnect()

    def test_protocol_conformance(self) -> None:
        """FileAudioSource conforms to the AudioSource protocol."""
        source = FileAudioSource(file_path="/tmp/test.wav")
        assert isinstance(source, AudioSource)

    def test_stream_protocol_conformance(self) -> None:
        """FileAudioStream conforms to the AudioStream protocol."""
        source = FileAudioSource(file_path="/tmp/test.wav")
        stream = FileAudioStream(source)
        assert isinstance(stream, AudioStream)

    def test_set_speaker_name(self) -> None:
        """set_speaker_name stores the name mapping."""
        source = FileAudioSource(file_path="/tmp/test.wav", speaker_id="user1")
        source.set_speaker_name("user1", "Bob")
        assert source._speaker_names["user1"] == "Bob"

    async def test_speaker_name_mapping_in_stream(self) -> None:
        """Stream uses speaker name mapping when available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav_file(wav_path, duration_s=0.02)

            source = FileAudioSource(
                file_path=wav_path,
                speaker_id="user1",
                speaker_name="Alice",
            )
            source.set_speaker_name("user1", "Bob")
            await source.connect()

            streams = await source.get_streams()
            async for _, meta in streams[0]:
                # Should use the mapped name, not the constructor name
                assert meta.speaker_name == "Bob"
                break

            await source.disconnect()
