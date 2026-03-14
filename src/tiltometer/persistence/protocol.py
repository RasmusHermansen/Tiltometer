"""Persistence protocol for session data storage."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SessionRepository(Protocol):
    """Protocol for session data persistence.

    Implementations provide storage for sentiment and influence data.
    Uses dict[str, Any] for payload types to decouple persistence
    from analysis-layer data structures.
    """

    async def initialize(self) -> None:
        """Initialize the storage backend (e.g., create tables, connect)."""
        ...

    async def store_sentiment(
        self,
        speaker_id: str,
        result: dict[str, Any],
        timestamp: float,
    ) -> None:
        """Store a sentiment analysis result.

        Args:
            speaker_id: Unique identifier for the speaker.
            result: Sentiment data as a dictionary.
            timestamp: Unix timestamp of the analysis.
        """
        ...

    async def store_influence(
        self,
        speaker_id: str,
        influence_data: dict[str, Any],
        timestamp: float,
    ) -> None:
        """Store an influence score update.

        Args:
            speaker_id: Unique identifier for the speaker.
            influence_data: Influence data as a dictionary.
            timestamp: Unix timestamp of the update.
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

    async def shutdown(self) -> None:
        """Close connections and release resources."""
        ...

    def is_ready(self) -> bool:
        """Check whether the repository is initialized and ready.

        Returns:
            True if the repository is ready to store/retrieve data.
        """
        ...
