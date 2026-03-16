"""Audio source protocols and data types for the Tiltometer pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import numpy as np


@dataclass(frozen=True)
class AudioChunk:
    """A single chunk of audio data from a source.

    Attributes:
        data: Raw audio samples as float32 mono PCM.
        timestamp: Seconds since stream start.
        sample_rate: Sample rate in Hz (expected 16000).
    """

    data: np.ndarray
    timestamp: float
    sample_rate: int


@dataclass(frozen=True)
class AudioChunkMeta:
    """Metadata associated with an audio chunk.

    Attributes:
        speaker_id: Unique identifier for the speaker, if known.
        speaker_name: Human-readable speaker name, if known.
        channel: Channel identifier (e.g., Discord channel ID).
        source_type: Origin of the audio ("discord" or "microphone").
    """

    speaker_id: str | None
    speaker_name: str | None
    channel: str | None
    source_type: str


@runtime_checkable
class AudioStream(Protocol):
    """Async iterator that yields audio chunks with metadata.

    An AudioStream represents a single stream of audio data,
    typically corresponding to one speaker or one input channel.
    """

    def __aiter__(self) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Return the async iterator.

        Returns:
            Async iterator yielding (AudioChunk, AudioChunkMeta) tuples.
        """
        ...


@runtime_checkable
class AudioSource(Protocol):
    """Protocol for pluggable audio sources.

    AudioSource provides a unified interface for different audio
    input backends (Discord voice, local microphone, file replay, etc.).

    Stream lifecycle varies by source type:
    - **Eager sources** (file, microphone) create all streams during
      connect() or get_streams(). Stream count is known upfront.
    - **Dynamic sources** (Discord) may create streams lazily as
      speakers join. get_streams() returns whatever exists so far.

    Callers should call get_streams() after connect() completes.
    For dynamic sources, new streams may appear on subsequent calls.
    """

    async def connect(self) -> None:
        """Connect to the audio source and prepare for streaming."""
        ...

    async def disconnect(self) -> None:
        """Disconnect from the audio source and release resources."""
        ...

    async def get_streams(self) -> list[AudioStream]:
        """Return currently active audio streams.

        For eager sources, returns all streams. For dynamic sources,
        may return an incomplete list that grows as speakers join.

        Returns:
            List of active AudioStream instances.
        """
        ...

    def is_connected(self) -> bool:
        """Check whether the source is currently connected.

        Returns:
            True if connected and ready to stream.
        """
        ...

    def set_speaker_name(self, speaker_id: str, name: str) -> None:
        """Associate a human-readable name with a speaker ID.

        Args:
            speaker_id: Unique identifier for the speaker.
            name: Human-readable display name.
        """
        ...
