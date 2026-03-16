"""Discord voice audio source using py-cord."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import discord
import janus
import numpy as np

from tiltometer.sources.base import AudioChunk, AudioChunkMeta

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from tiltometer.config import TiltometerSettings

logger = logging.getLogger(__name__)


class DiscordAudioStream:
    """Async iterator over audio from a single Discord user.

    Wraps a janus async queue that receives audio data from
    the StreamingSink's write callback.
    """

    def __init__(
        self,
        user_id: str,
        queue: Any,  # janus.AsyncQueue[bytes | None]
        speaker_name: str | None = None,
        channel: str | None = None,
    ) -> None:
        """Initialize the stream for a specific Discord user.

        Args:
            user_id: Discord user ID string.
            queue: Janus async queue receiving raw audio bytes.
            speaker_name: Human-readable speaker name, if known.
            channel: Channel identifier, if known.
        """
        self._user_id = user_id
        self._queue = queue
        self._speaker_name = speaker_name
        self._channel = channel
        self._timestamp = 0.0

    def __aiter__(self) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Return async iterator.

        Returns:
            Async iterator yielding (AudioChunk, AudioChunkMeta) tuples.
        """
        return self._generate()

    async def _generate(
        self,
    ) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Yield audio chunks from the queue.

        Yields:
            Tuples of (AudioChunk, AudioChunkMeta) for each received
            audio packet. Stops when None sentinel is received.
        """
        while True:
            data = await self._queue.get()
            if data is None:
                break
            # Discord sends 48kHz stereo int16 PCM
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            chunk = AudioChunk(
                data=samples,
                timestamp=self._timestamp,
                sample_rate=48000,
            )
            meta = AudioChunkMeta(
                speaker_id=self._user_id,
                speaker_name=self._speaker_name,
                channel=self._channel,
                source_type="discord",
            )
            self._timestamp += len(samples) / 48000
            yield chunk, meta


class DiscordAudioSource:
    """AudioSource implementation for Discord voice channels.

    Uses py-cord to join a voice channel and capture per-user audio
    streams via a custom Sink. Each user gets their own AudioStream
    backed by a janus queue for thread-to-async bridging.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        """Initialize with Discord bot settings.

        Args:
            settings: Application settings containing discord_token.
        """
        self._token = settings.discord_token
        self._connected = False
        self._bot: Any = None  # discord.Bot
        self._voice_client: Any = None
        self._streams: dict[str, DiscordAudioStream] = {}
        self._queues: dict[str, Any] = {}  # janus.Queue per user
        self._speaker_names: dict[str, str] = {}
        self._channel_id: str | None = None

    async def connect(self) -> None:
        """Initialize the Discord bot and prepare for voice connection.

        Note: The bot must be started separately. This method sets up
        the bot instance and marks the source as ready to connect to
        voice channels when a guild is available.
        """
        intents = discord.Intents.default()
        intents.voice_states = True
        self._bot = discord.Bot(intents=intents)  # type: ignore[no-untyped-call]
        self._connected = True
        logger.info("Discord audio source initialized")

    async def disconnect(self) -> None:
        """Disconnect from voice and clean up."""
        # Signal all streams to stop and close queues
        for queue in self._queues.values():
            queue.sync_q.put(None)
        for queue in self._queues.values():
            queue.close()
            await queue.wait_closed()

        if self._voice_client:
            self._voice_client.stop_recording()
            await self._voice_client.disconnect()
            self._voice_client = None

        self._streams.clear()
        self._queues.clear()
        self._connected = False
        logger.info("Discord audio source disconnected")

    async def get_streams(self) -> list[DiscordAudioStream]:
        """Return active per-user audio streams.

        Returns:
            List of DiscordAudioStream instances, one per user.
        """
        return list(self._streams.values())

    def is_connected(self) -> bool:
        """Check connection status.

        Returns:
            True if connected and ready to stream.
        """
        return self._connected

    def set_speaker_name(self, speaker_id: str, name: str) -> None:
        """Map a Discord user ID to a display name.

        Args:
            speaker_id: Discord user ID string.
            name: Human-readable display name.
        """
        self._speaker_names[speaker_id] = name

    def _get_or_create_stream(self, user_id: str) -> DiscordAudioStream:
        """Get or create a stream for a user.

        Args:
            user_id: Discord user ID string.

        Returns:
            DiscordAudioStream for the given user.
        """
        if user_id not in self._streams:
            q: janus.Queue[bytes | None] = janus.Queue()
            self._queues[user_id] = q
            self._streams[user_id] = DiscordAudioStream(
                user_id=user_id,
                queue=q.async_q,
                speaker_name=self._speaker_names.get(user_id),
                channel=self._channel_id,
            )
        return self._streams[user_id]

    def _on_audio_data(self, user_id: str, data: bytes) -> None:
        """Callback for receiving audio data from Discord.

        Called from a sync context (Discord's audio thread).
        Pushes data to the user's janus sync queue.

        Args:
            user_id: Discord user ID string.
            data: Raw audio bytes (48kHz stereo int16 PCM).
        """
        self._get_or_create_stream(user_id)
        self._queues[user_id].sync_q.put(data)
