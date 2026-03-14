"""Tests for the NullRepository implementation."""

from __future__ import annotations

from tiltometer.persistence.null import NullRepository
from tiltometer.persistence.protocol import SessionRepository


class TestNullRepository:
    """Tests for NullRepository — the no-op persistence backend."""

    def test_protocol_conformance(self) -> None:
        """NullRepository conforms to the SessionRepository protocol."""
        repo = NullRepository()
        assert isinstance(repo, SessionRepository)

    def test_is_ready(self) -> None:
        """NullRepository is always ready."""
        repo = NullRepository()
        assert repo.is_ready() is True

    async def test_initialize_no_error(self) -> None:
        """initialize() completes without error."""
        repo = NullRepository()
        await repo.initialize()

    async def test_shutdown_no_error(self) -> None:
        """shutdown() completes without error."""
        repo = NullRepository()
        await repo.shutdown()

    async def test_store_sentiment_no_error(self) -> None:
        """store_sentiment() silently discards data."""
        repo = NullRepository()
        await repo.store_sentiment("speaker1", {"emotion": "joy"}, 1000.0)

    async def test_store_influence_no_error(self) -> None:
        """store_influence() silently discards data."""
        repo = NullRepository()
        await repo.store_influence("speaker1", {"score": 0.5}, 1000.0)

    async def test_get_sentiment_history_empty(self) -> None:
        """get_sentiment_history() always returns empty list."""
        repo = NullRepository()
        result = await repo.get_sentiment_history("speaker1", window_s=60.0)
        assert result == []

    async def test_get_influence_history_empty(self) -> None:
        """get_influence_history() always returns empty list."""
        repo = NullRepository()
        result = await repo.get_influence_history("speaker1", window_s=60.0)
        assert result == []

    async def test_initialize_and_shutdown_cycle(self) -> None:
        """Full lifecycle (init -> use -> shutdown) works without error."""
        repo = NullRepository()
        await repo.initialize()
        assert repo.is_ready() is True
        await repo.store_sentiment("s1", {"data": 1}, 100.0)
        await repo.store_influence("s1", {"data": 2}, 100.0)
        await repo.shutdown()
        assert repo.is_ready() is True  # Still ready — it's always ready
