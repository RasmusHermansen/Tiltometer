"""Audio source protocols and data types."""

from tiltometer.sources.base import (
    AudioChunk,
    AudioChunkMeta,
    AudioSource,
    AudioStream,
)
from tiltometer.sources.discord import DiscordAudioSource
from tiltometer.sources.file import FileAudioSource

__all__ = [
    "AudioChunk",
    "AudioChunkMeta",
    "AudioSource",
    "AudioStream",
    "DiscordAudioSource",
    "FileAudioSource",
]
