"""Tests for the PostgresRepository implementation."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tiltometer.config import TiltometerSettings
from tiltometer.persistence.postgres import CREATE_TABLES_SQL, PostgresRepository
from tiltometer.persistence.protocol import SessionRepository


@pytest.fixture
def pg_settings() -> TiltometerSettings:
    """Settings with a database URL configured."""
    return TiltometerSettings(
        database_url="postgresql://user:pass@localhost/tiltometer_test"
    )


@pytest.fixture
def mock_pool() -> tuple[MagicMock, AsyncMock]:
    """Mock asyncpg pool and connection.

    asyncpg's pool.acquire() returns an async context manager (not a
    coroutine), so we use MagicMock for the pool and set up acquire()
    to return a context manager that yields an AsyncMock connection.

    Returns:
        Tuple of (pool, conn) mocks with acquire() context manager set up.
    """
    pool = MagicMock()
    conn = AsyncMock()
    # acquire() returns an async context manager directly (not a coroutine)
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = ctx
    # close() is async
    pool.close = AsyncMock()
    return pool, conn


class TestPostgresRepository:
    """Tests for PostgresRepository — PostgreSQL persistence backend."""

    def test_protocol_conformance(self, pg_settings: TiltometerSettings) -> None:
        """PostgresRepository conforms to the SessionRepository protocol."""
        repo = PostgresRepository(pg_settings)
        assert isinstance(repo, SessionRepository)

    def test_is_ready_before_init(self, pg_settings: TiltometerSettings) -> None:
        """is_ready() returns False before initialize()."""
        repo = PostgresRepository(pg_settings)
        assert repo.is_ready() is False

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_initialize_creates_pool(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """initialize() creates a connection pool with the correct URL."""
        pool, _conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        mock_asyncpg.create_pool.assert_awaited_once_with(
            "postgresql://user:pass@localhost/tiltometer_test"
        )
        assert repo.is_ready() is True

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_initialize_creates_tables(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """initialize() executes CREATE TABLE SQL."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        conn.execute.assert_awaited_once_with(CREATE_TABLES_SQL)

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_store_sentiment_inserts(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """store_sentiment() inserts a row with correct parameters."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        # Reset conn.execute after initialization
        conn.execute.reset_mock()

        result: dict[str, Any] = {"emotion": "joy", "score": 0.9}
        await repo.store_sentiment("speaker1", result, 1000.0)

        conn.execute.assert_awaited_once()
        call_args = conn.execute.call_args
        assert "INSERT INTO sentiment_events" in call_args[0][0]
        assert call_args[0][1] == "speaker1"
        assert call_args[0][2] == json.dumps(result)
        assert call_args[0][3] == 1000.0
        assert call_args[0][4] is None  # session_id default

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_store_sentiment_with_session_id(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """store_sentiment() includes session_id when provided."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()
        conn.execute.reset_mock()

        result: dict[str, Any] = {"emotion": "joy", "score": 0.9}
        await repo.store_sentiment("speaker1", result, 1000.0, session_id="sess-abc")

        call_args = conn.execute.call_args
        assert call_args[0][4] == "sess-abc"

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_store_influence_inserts(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """store_influence() inserts a row with correct parameters."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()
        conn.execute.reset_mock()

        data: dict[str, Any] = {"score": 0.75, "direction": "positive"}
        await repo.store_influence("speaker2", data, 2000.0)

        conn.execute.assert_awaited_once()
        call_args = conn.execute.call_args
        assert "INSERT INTO influence_snapshots" in call_args[0][0]
        assert call_args[0][1] == "speaker2"
        assert call_args[0][2] == json.dumps(data)
        assert call_args[0][3] == 2000.0
        assert call_args[0][4] is None  # session_id default

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_store_influence_with_session_id(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """store_influence() includes session_id when provided."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()
        conn.execute.reset_mock()

        data: dict[str, Any] = {"score": 0.75}
        await repo.store_influence("speaker2", data, 2000.0, session_id="sess-xyz")

        call_args = conn.execute.call_args
        assert call_args[0][4] == "sess-xyz"

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_get_sentiment_history_queries(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """get_sentiment_history() queries with speaker_id and time filter."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        # Return mock rows
        conn.fetch.return_value = [
            {"result_json": '{"emotion": "joy"}', "timestamp": 999.0},
            {"result_json": '{"emotion": "anger"}', "timestamp": 998.0},
        ]

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        results = await repo.get_sentiment_history("speaker1", window_s=30.0)

        conn.fetch.assert_awaited_once()
        call_args = conn.fetch.call_args
        assert "SELECT" in call_args[0][0]
        assert "sentiment_events" in call_args[0][0]
        assert call_args[0][1] == "speaker1"
        assert results == [{"emotion": "joy"}, {"emotion": "anger"}]

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_get_influence_history_queries(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """get_influence_history() queries with speaker_id and time filter."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        conn.fetch.return_value = [
            {"data_json": '{"score": 0.5}', "timestamp": 999.0},
        ]

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        results = await repo.get_influence_history("speaker1", window_s=60.0)

        conn.fetch.assert_awaited_once()
        call_args = conn.fetch.call_args
        assert "influence_snapshots" in call_args[0][0]
        assert results == [{"score": 0.5}]

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_create_session(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """create_session() inserts a session record."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()
        conn.execute.reset_mock()

        await repo.create_session("sess-1", "discord", 1000.0)

        conn.execute.assert_awaited_once()
        call_args = conn.execute.call_args
        assert "INSERT INTO sessions" in call_args[0][0]
        assert call_args[0][1] == "sess-1"
        assert call_args[0][2] == "discord"
        assert call_args[0][3] == 1000.0

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_end_session(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """end_session() updates ended_at."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()
        conn.execute.reset_mock()

        await repo.end_session("sess-1", 2000.0)

        conn.execute.assert_awaited_once()
        call_args = conn.execute.call_args
        assert "UPDATE sessions" in call_args[0][0]
        assert call_args[0][1] == 2000.0
        assert call_args[0][2] == "sess-1"

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_get_session(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """get_session() returns session data."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        conn.fetchrow.return_value = {
            "id": "sess-1",
            "audio_source": "discord",
            "started_at": 1000.0,
            "ended_at": 2000.0,
        }

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        result = await repo.get_session("sess-1")

        assert result is not None
        assert result["session_id"] == "sess-1"
        assert result["audio_source"] == "discord"
        assert result["started_at"] == 1000.0
        assert result["ended_at"] == 2000.0

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_get_session_not_found(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """get_session() returns None for nonexistent session."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)
        conn.fetchrow.return_value = None

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        result = await repo.get_session("nonexistent")
        assert result is None

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_list_sessions(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """list_sessions() returns ordered sessions."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        conn.fetch.return_value = [
            {
                "id": "sess-2",
                "audio_source": "file",
                "started_at": 2000.0,
                "ended_at": 3000.0,
            },
            {
                "id": "sess-1",
                "audio_source": "discord",
                "started_at": 1000.0,
                "ended_at": 1500.0,
            },
        ]

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        results = await repo.list_sessions(limit=10, offset=0)

        assert len(results) == 2
        assert results[0]["session_id"] == "sess-2"
        assert results[1]["session_id"] == "sess-1"

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_get_session_sentiment(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """get_session_sentiment() returns all sentiment events for a session."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        conn.fetch.return_value = [
            {
                "speaker_id": "user1",
                "result_json": '{"text": "hello", "valence": 0.5}',
                "timestamp": 1000.0,
            },
        ]

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        results = await repo.get_session_sentiment("sess-1")

        assert len(results) == 1
        assert results[0]["speaker_id"] == "user1"
        assert results[0]["text"] == "hello"
        assert results[0]["timestamp"] == 1000.0

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_get_session_influence(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """get_session_influence() returns all influence events for a session."""
        pool, conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        conn.fetch.return_value = [
            {
                "speaker_id": "user1",
                "data_json": '{"dominance_score": 0.8}',
                "timestamp": 1000.0,
            },
        ]

        repo = PostgresRepository(pg_settings)
        await repo.initialize()

        results = await repo.get_session_influence("sess-1")

        assert len(results) == 1
        assert results[0]["speaker_id"] == "user1"
        assert results[0]["dominance_score"] == 0.8

    @patch("tiltometer.persistence.postgres.asyncpg")
    async def test_shutdown_closes_pool(
        self,
        mock_asyncpg: MagicMock,
        pg_settings: TiltometerSettings,
        mock_pool: tuple[AsyncMock, AsyncMock],
    ) -> None:
        """shutdown() closes the pool and sets ready to False."""
        pool, _conn = mock_pool
        mock_asyncpg.create_pool = AsyncMock(return_value=pool)

        repo = PostgresRepository(pg_settings)
        await repo.initialize()
        assert repo.is_ready() is True

        await repo.shutdown()

        pool.close.assert_awaited_once()
        assert repo.is_ready() is False

    async def test_store_sentiment_before_init(
        self, pg_settings: TiltometerSettings
    ) -> None:
        """store_sentiment() silently returns when not initialized."""
        repo = PostgresRepository(pg_settings)
        # Should not raise
        await repo.store_sentiment("speaker1", {"data": 1}, 100.0)

    async def test_get_sentiment_history_before_init(
        self, pg_settings: TiltometerSettings
    ) -> None:
        """get_sentiment_history() returns empty list when not initialized."""
        repo = PostgresRepository(pg_settings)
        result = await repo.get_sentiment_history("speaker1")
        assert result == []

    async def test_create_session_before_init(
        self, pg_settings: TiltometerSettings
    ) -> None:
        """create_session() silently returns when not initialized."""
        repo = PostgresRepository(pg_settings)
        await repo.create_session("sess-1", "discord", 1000.0)

    async def test_list_sessions_before_init(
        self, pg_settings: TiltometerSettings
    ) -> None:
        """list_sessions() returns empty list when not initialized."""
        repo = PostgresRepository(pg_settings)
        result = await repo.list_sessions()
        assert result == []
