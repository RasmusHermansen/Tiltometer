"""Tests for the Discord audio source implementation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tiltometer.config import TiltometerSettings
from tiltometer.sources.base import AudioSource, AudioStream
from tiltometer.sources.discord import DiscordAudioSource, DiscordAudioStream


@pytest.fixture
def discord_settings() -> TiltometerSettings:
    """Settings with a Discord token configured."""
    return TiltometerSettings(discord_token="test-token-12345")


class TestDiscordAudioStream:
    """Tests for DiscordAudioStream — per-user audio iterator."""

    def test_creation(self) -> None:
        """DiscordAudioStream can be instantiated."""
        queue = AsyncMock()
        stream = DiscordAudioStream(
            user_id="user1",
            queue=queue,
            speaker_name="Alice",
            channel="general",
        )
        assert stream._user_id == "user1"
        assert stream._speaker_name == "Alice"
        assert stream._channel == "general"

    def test_protocol_conformance(self) -> None:
        """DiscordAudioStream conforms to AudioStream protocol."""
        queue = AsyncMock()
        stream = DiscordAudioStream(user_id="user1", queue=queue)
        assert isinstance(stream, AudioStream)

    def test_aiter_returns_iterator(self) -> None:
        """__aiter__ returns an async iterator."""
        queue = AsyncMock()
        stream = DiscordAudioStream(user_id="user1", queue=queue)
        result = stream.__aiter__()
        assert hasattr(result, "__anext__")


class TestDiscordAudioSource:
    """Tests for DiscordAudioSource — Discord voice channel integration."""

    def test_creation(self, discord_settings: TiltometerSettings) -> None:
        """DiscordAudioSource can be instantiated with settings."""
        source = DiscordAudioSource(discord_settings)
        assert source._token == "test-token-12345"
        assert source.is_connected() is False

    @patch("tiltometer.sources.discord.discord")
    async def test_connect_sets_connected(
        self,
        mock_discord: MagicMock,
        discord_settings: TiltometerSettings,
    ) -> None:
        """connect() initializes bot and sets is_connected to True."""
        mock_discord.Intents.default.return_value = MagicMock()
        mock_discord.Bot.return_value = MagicMock()

        source = DiscordAudioSource(discord_settings)
        await source.connect()

        assert source.is_connected() is True
        mock_discord.Bot.assert_called_once()

    @patch("tiltometer.sources.discord.discord")
    async def test_disconnect_clears_state(
        self,
        mock_discord: MagicMock,
        discord_settings: TiltometerSettings,
    ) -> None:
        """disconnect() clears streams, queues, and sets connected False."""
        mock_discord.Intents.default.return_value = MagicMock()
        mock_discord.Bot.return_value = MagicMock()

        source = DiscordAudioSource(discord_settings)
        await source.connect()
        assert source.is_connected() is True

        await source.disconnect()

        assert source.is_connected() is False
        assert len(source._streams) == 0
        assert len(source._queues) == 0

    async def test_get_streams_empty(
        self, discord_settings: TiltometerSettings
    ) -> None:
        """get_streams() returns empty list when no users connected."""
        source = DiscordAudioSource(discord_settings)
        streams = await source.get_streams()
        assert streams == []

    def test_set_speaker_name(self, discord_settings: TiltometerSettings) -> None:
        """set_speaker_name() stores the name mapping."""
        source = DiscordAudioSource(discord_settings)
        source.set_speaker_name("user123", "Alice")
        assert source._speaker_names["user123"] == "Alice"

    def test_protocol_conformance(self, discord_settings: TiltometerSettings) -> None:
        """DiscordAudioSource conforms to AudioSource protocol."""
        source = DiscordAudioSource(discord_settings)
        assert isinstance(source, AudioSource)

    @patch("tiltometer.sources.discord.janus")
    def test_get_or_create_stream_new_user(
        self,
        mock_janus: MagicMock,
        discord_settings: TiltometerSettings,
    ) -> None:
        """_get_or_create_stream() creates a new stream for unknown user."""
        mock_queue = MagicMock()
        mock_queue.async_q = AsyncMock()
        mock_queue.sync_q = MagicMock()
        mock_janus.Queue.return_value = mock_queue

        source = DiscordAudioSource(discord_settings)
        stream = source._get_or_create_stream("user1")

        assert isinstance(stream, DiscordAudioStream)
        assert "user1" in source._streams
        assert "user1" in source._queues

    @patch("tiltometer.sources.discord.janus")
    def test_get_or_create_stream_existing_user(
        self,
        mock_janus: MagicMock,
        discord_settings: TiltometerSettings,
    ) -> None:
        """_get_or_create_stream() returns existing stream for known user."""
        mock_queue = MagicMock()
        mock_queue.async_q = AsyncMock()
        mock_queue.sync_q = MagicMock()
        mock_janus.Queue.return_value = mock_queue

        source = DiscordAudioSource(discord_settings)
        stream1 = source._get_or_create_stream("user1")
        stream2 = source._get_or_create_stream("user1")

        assert stream1 is stream2
        mock_janus.Queue.assert_called_once()

    @patch("tiltometer.sources.discord.janus")
    def test_on_audio_data(
        self,
        mock_janus: MagicMock,
        discord_settings: TiltometerSettings,
    ) -> None:
        """_on_audio_data() pushes data to the user's sync queue."""
        mock_queue = MagicMock()
        mock_queue.async_q = AsyncMock()
        mock_queue.sync_q = MagicMock()
        mock_janus.Queue.return_value = mock_queue

        source = DiscordAudioSource(discord_settings)
        source._on_audio_data("user1", b"\x00\x01\x02\x03")

        mock_queue.sync_q.put.assert_called_once_with(b"\x00\x01\x02\x03")
