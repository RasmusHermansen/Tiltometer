"""Null persistence repository — no-op implementation."""

from __future__ import annotations

from typing import Any


class NullRepository:
    """SessionRepository implementation that discards all data.

    Used when persistence_enabled is False. All methods are no-ops
    that silently succeed without storing anything.
    """

    async def initialize(self) -> None:
        """No-op initialization."""

    async def store_sentiment(
        self,
        speaker_id: str,
        result: dict[str, Any],
        timestamp: float,
        *,
        session_id: str | None = None,
    ) -> None:
        """Discard sentiment data."""

    async def store_influence(
        self,
        speaker_id: str,
        influence_data: dict[str, Any],
        timestamp: float,
        *,
        session_id: str | None = None,
    ) -> None:
        """Discard influence data."""

    async def get_sentiment_history(
        self, speaker_id: str, window_s: float = 60.0
    ) -> list[dict[str, Any]]:
        """Return empty history.

        Args:
            speaker_id: Unique identifier for the speaker.
            window_s: Time window in seconds (ignored).

        Returns:
            Always an empty list.
        """
        return []

    async def get_influence_history(
        self, speaker_id: str, window_s: float = 60.0
    ) -> list[dict[str, Any]]:
        """Return empty history.

        Args:
            speaker_id: Unique identifier for the speaker.
            window_s: Time window in seconds (ignored).

        Returns:
            Always an empty list.
        """
        return []

    async def create_session(
        self, session_id: str, audio_source: str, started_at: float
    ) -> None:
        """No-op session creation."""

    async def end_session(self, session_id: str, ended_at: float) -> None:
        """No-op session end."""

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Return None — no sessions stored.

        Args:
            session_id: Session identifier (ignored).

        Returns:
            Always None.
        """
        return None

    async def list_sessions(
        self, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Return empty session list.

        Args:
            limit: Maximum number of sessions (ignored).
            offset: Offset (ignored).

        Returns:
            Always an empty list.
        """
        return []

    async def get_session_sentiment(
        self,
        session_id: str,
        *,
        limit: int = 10_000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return empty sentiment list.

        Args:
            session_id: Session identifier (ignored).
            limit: Maximum number of events (ignored).
            offset: Offset (ignored).

        Returns:
            Always an empty list.
        """
        return []

    async def get_session_influence(
        self,
        session_id: str,
        *,
        limit: int = 10_000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return empty influence list.

        Args:
            session_id: Session identifier (ignored).
            limit: Maximum number of events (ignored).
            offset: Offset (ignored).

        Returns:
            Always an empty list.
        """
        return []

    async def shutdown(self) -> None:
        """No-op shutdown."""

    def is_ready(self) -> bool:
        """Always ready (nothing to initialize).

        Returns:
            Always True.
        """
        return True
