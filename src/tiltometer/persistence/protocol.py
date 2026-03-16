"""Persistence protocol for session data storage."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SessionRepository(Protocol):
    """Protocol for session data persistence.

    Implementations provide storage for sentiment, influence, and session
    lifecycle data. Uses dict[str, Any] for payload types to decouple
    persistence from analysis-layer data structures.
    """

    async def initialize(self) -> None:
        """Initialize the storage backend (e.g., create tables, connect)."""
        ...

    async def store_sentiment(
        self,
        speaker_id: str,
        result: dict[str, Any],
        timestamp: float,
        *,
        session_id: str | None = None,
    ) -> None:
        """Store a sentiment analysis result.

        Args:
            speaker_id: Unique identifier for the speaker.
            result: Sentiment data as a dictionary.
            timestamp: Unix timestamp of the analysis.
            session_id: Optional session identifier.
        """
        ...

    async def store_influence(
        self,
        speaker_id: str,
        influence_data: dict[str, Any],
        timestamp: float,
        *,
        session_id: str | None = None,
    ) -> None:
        """Store an influence score update.

        Args:
            speaker_id: Unique identifier for the speaker.
            influence_data: Influence data as a dictionary.
            timestamp: Unix timestamp of the update.
            session_id: Optional session identifier.
        """
        ...

    async def get_sentiment_history(
        self,
        speaker_id: str,
        window_s: float = 60.0,
    ) -> list[dict[str, Any]]:
        """Retrieve recent sentiment results for a speaker.

        Args:
            speaker_id: Unique identifier for the speaker.
            window_s: Time window in seconds to look back.

        Returns:
            List of sentiment result dictionaries, newest first.
        """
        ...

    async def get_influence_history(
        self,
        speaker_id: str,
        window_s: float = 60.0,
    ) -> list[dict[str, Any]]:
        """Retrieve recent influence data for a speaker.

        Args:
            speaker_id: Unique identifier for the speaker.
            window_s: Time window in seconds to look back.

        Returns:
            List of influence data dictionaries, newest first.
        """
        ...

    async def create_session(
        self,
        session_id: str,
        audio_source: str,
        started_at: float,
    ) -> None:
        """Create a new session record.

        Args:
            session_id: Unique session identifier.
            audio_source: Audio source type (e.g., 'discord', 'microphone').
            started_at: Unix timestamp when the session started.
        """
        ...

    async def end_session(self, session_id: str, ended_at: float) -> None:
        """Mark a session as ended.

        Args:
            session_id: Session identifier to end.
            ended_at: Unix timestamp when the session ended.
        """
        ...

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve a single session by ID.

        Args:
            session_id: Session identifier.

        Returns:
            Session data dictionary, or None if not found.
        """
        ...

    async def list_sessions(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List sessions ordered by most recent first.

        Args:
            limit: Maximum number of sessions to return.
            offset: Number of sessions to skip.

        Returns:
            List of session data dictionaries.
        """
        ...

    async def get_session_sentiment(
        self,
        session_id: str,
        *,
        limit: int = 10_000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve sentiment events for a session.

        Args:
            session_id: Session identifier.
            limit: Maximum number of events to return.
            offset: Number of events to skip.

        Returns:
            List of sentiment event dictionaries.
        """
        ...

    async def get_session_influence(
        self,
        session_id: str,
        *,
        limit: int = 10_000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve influence snapshots for a session.

        Args:
            session_id: Session identifier.
            limit: Maximum number of events to return.
            offset: Number of events to skip.

        Returns:
            List of influence data dictionaries.
        """
        ...

    async def shutdown(self) -> None:
        """Close connections and release resources."""
        ...

    def is_ready(self) -> bool:
        """Check whether the repository is initialized and ready.

        Returns:
            True if the repository is ready to store/retrieve data.
        """
        ...
