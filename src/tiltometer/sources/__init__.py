"""Audio source protocols and data types."""

from tiltometer.sources.base import (
    AudioChunk,
    AudioChunkMeta,
    AudioSource,
    AudioStream,
)
from tiltometer.sources.discord import DiscordAudioSource
from tiltometer.sources.file import FileAudioSource
from tiltometer.sources.microphone import MicrophoneAudioSource

__all__ = [
    "AudioChunk",
    "AudioChunkMeta",
    "AudioSource",
    "AudioStream",
    "DiscordAudioSource",
    "FileAudioSource",
    "MicrophoneAudioSource",
]
