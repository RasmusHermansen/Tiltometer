"""Tests for audio source protocols and data types."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
import pytest

from tiltometer.sources.base import (
    AudioChunk,
    AudioChunkMeta,
    AudioSource,
    AudioStream,
)


class TestAudioChunk:
    """Tests for the AudioChunk frozen dataclass."""

    def test_creation(self) -> None:
        """AudioChunk can be created with valid fields."""
        data = np.zeros(160, dtype=np.float32)
        chunk = AudioChunk(data=data, timestamp=0.0, sample_rate=16000)
        assert chunk.sample_rate == 16000
        assert chunk.timestamp == 0.0
        np.testing.assert_array_equal(chunk.data, data)

    def test_frozen(self) -> None:
        """AudioChunk is immutable."""
        chunk = AudioChunk(
            data=np.zeros(160, dtype=np.float32),
            timestamp=0.0,
            sample_rate=16000,
        )
        with pytest.raises(AttributeError):
            chunk.timestamp = 1.0  # type: ignore[misc]


class TestAudioChunkMeta:
    """Tests for the AudioChunkMeta frozen dataclass."""

    def test_creation_with_values(self) -> None:
        """AudioChunkMeta can be created with all fields populated."""
        meta = AudioChunkMeta(
            speaker_id="user123",
            speaker_name="Alice",
            channel="general",
            source_type="discord",
        )
        assert meta.speaker_id == "user123"
        assert meta.speaker_name == "Alice"
        assert meta.channel == "general"
        assert meta.source_type == "discord"

    def test_creation_with_none(self) -> None:
        """AudioChunkMeta allows None for optional fields."""
        meta = AudioChunkMeta(
            speaker_id=None,
            speaker_name=None,
            channel=None,
            source_type="microphone",
        )
        assert meta.speaker_id is None
        assert meta.source_type == "microphone"

    def test_frozen(self) -> None:
        """AudioChunkMeta is immutable."""
        meta = AudioChunkMeta(
            speaker_id="user123",
            speaker_name="Alice",
            channel="general",
            source_type="discord",
        )
        with pytest.raises(AttributeError):
            meta.speaker_id = "other"  # type: ignore[misc]


class TestAudioStreamProtocol:
    """Tests for the AudioStream protocol."""

    def test_conforming_class(self) -> None:
        """A class implementing __aiter__ conforms to AudioStream."""

        class MockStream:
            def __aiter__(self) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
                return self._generate()

            async def _generate(
                self,
            ) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
                chunk = AudioChunk(
                    data=np.zeros(160, dtype=np.float32),
                    timestamp=0.0,
                    sample_rate=16000,
                )
                meta = AudioChunkMeta(
                    speaker_id="user1",
                    speaker_name="Test",
                    channel=None,
                    source_type="microphone",
                )
                yield chunk, meta

        assert isinstance(MockStream(), AudioStream)

    def test_non_conforming_class(self) -> None:
        """A class without __aiter__ does not conform to AudioStream."""

        class NotAStream:
            pass

        assert not isinstance(NotAStream(), AudioStream)


class TestAudioSourceProtocol:
    """Tests for the AudioSource protocol."""

    def test_conforming_class(self) -> None:
        """A class with all required methods conforms to AudioSource."""

        class MockSource:
            async def connect(self) -> None:
                pass

            async def disconnect(self) -> None:
                pass

            async def get_streams(self) -> list[AudioStream]:
                return []

            def is_connected(self) -> bool:
                return True

            def set_speaker_name(self, speaker_id: str, name: str) -> None:
                pass

        assert isinstance(MockSource(), AudioSource)

    def test_non_conforming_class(self) -> None:
        """A class missing required methods does not conform."""

        class PartialSource:
            async def connect(self) -> None:
                pass

        assert not isinstance(PartialSource(), AudioSource)
