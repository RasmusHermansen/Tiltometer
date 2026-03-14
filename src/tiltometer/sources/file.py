"""Audio source that reads from WAV files for testing and replay."""

from __future__ import annotations

import struct
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tiltometer.sources.base import AudioChunk, AudioChunkMeta

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class FileAudioSource:
    """Audio source that reads from a WAV file.

    Reads a WAV file into memory on connect and yields chunks of audio
    data via an async stream. Useful for testing and replay scenarios.

    Args:
        file_path: Path to the WAV file to read.
        speaker_id: Optional speaker identifier for metadata.
        speaker_name: Optional speaker name for metadata.
        chunk_duration_s: Duration of each yielded chunk in seconds.
    """

    def __init__(
        self,
        file_path: str | Path,
        speaker_id: str | None = None,
        speaker_name: str | None = None,
        chunk_duration_s: float = 0.02,
    ) -> None:
        self._file_path = Path(file_path)
        self._speaker_id = speaker_id
        self._speaker_name = speaker_name
        self._chunk_duration_s = chunk_duration_s
        self._connected = False
        self._speaker_names: dict[str, str] = {}
        self._audio_data: np.ndarray | None = None
        self._sample_rate: int = 16000

    async def connect(self) -> None:
        """Open the WAV file and read all frames into memory.

        Converts int16 PCM data to float32 in the range [-1.0, 1.0].

        Raises:
            FileNotFoundError: If the WAV file does not exist.
            wave.Error: If the file is not a valid WAV file.
        """
        with wave.open(str(self._file_path), "rb") as wf:
            self._sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw_data = wf.readframes(n_frames)

        if sample_width == 2:
            # 16-bit PCM: unpack as int16, convert to float32
            n_samples = len(raw_data) // 2
            samples = np.array(
                struct.unpack(f"<{n_samples}h", raw_data),
                dtype=np.float32,
            )
            samples = samples / 32768.0
        else:
            # Assume float32 or other format - try direct conversion
            samples = np.frombuffer(raw_data, dtype=np.float32).copy()

        # If stereo, reshape and average to mono
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels)
            samples = samples.mean(axis=1).astype(np.float32)

        self._audio_data = samples
        self._connected = True

    async def disconnect(self) -> None:
        """Release audio data and mark as disconnected."""
        self._audio_data = None
        self._connected = False

    async def get_streams(self) -> list[FileAudioStream]:
        """Return a single stream over the loaded audio data.

        Returns:
            List containing one FileAudioStream.

        Raises:
            RuntimeError: If not connected.
        """
        if not self._connected or self._audio_data is None:
            msg = "FileAudioSource is not connected"
            raise RuntimeError(msg)
        return [FileAudioStream(self)]

    def is_connected(self) -> bool:
        """Check whether the source is currently connected.

        Returns:
            True if connected and audio data is loaded.
        """
        return self._connected

    def set_speaker_name(self, speaker_id: str, name: str) -> None:
        """Associate a human-readable name with a speaker ID.

        Args:
            speaker_id: Unique identifier for the speaker.
            name: Human-readable display name.
        """
        self._speaker_names[speaker_id] = name


class FileAudioStream:
    """Async iterator over chunks of a WAV file.

    Yields AudioChunk and AudioChunkMeta tuples, splitting the loaded
    audio data into fixed-duration chunks.

    Args:
        source: The FileAudioSource providing audio data and metadata.
    """

    def __init__(self, source: FileAudioSource) -> None:
        self._source = source
        self._position = 0

    def __aiter__(self) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Return the async iterator.

        Returns:
            Async iterator yielding (AudioChunk, AudioChunkMeta) tuples.
        """
        return self._generate()

    async def _generate(
        self,
    ) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Generate audio chunks from the loaded WAV data.

        Yields:
            Tuples of (AudioChunk, AudioChunkMeta) for each chunk.
        """
        source = self._source
        audio_data = source._audio_data
        sample_rate = source._sample_rate

        if audio_data is None:
            return

        chunk_samples = int(source._chunk_duration_s * sample_rate)
        total_samples = len(audio_data)

        # Resolve speaker name from mapping or use default
        speaker_name = source._speaker_name
        if source._speaker_id and source._speaker_id in source._speaker_names:
            speaker_name = source._speaker_names[source._speaker_id]

        meta = AudioChunkMeta(
            speaker_id=source._speaker_id,
            speaker_name=speaker_name,
            channel=None,
            source_type="file",
        )

        position = 0
        while position < total_samples:
            end = min(position + chunk_samples, total_samples)
            samples_slice = audio_data[position:end]

            chunk = AudioChunk(
                data=samples_slice,
                timestamp=position / sample_rate,
                sample_rate=sample_rate,
            )

            yield chunk, meta
            position = end
