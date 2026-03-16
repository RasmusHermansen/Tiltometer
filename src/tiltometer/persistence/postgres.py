"""PostgreSQL persistence repository using asyncpg."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any

import asyncpg

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings

logger = logging.getLogger(__name__)

# SQL for table creation
CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS sentiment_events (
    id SERIAL PRIMARY KEY,
    speaker_id TEXT NOT NULL,
    result_json JSONB NOT NULL,
    timestamp DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS influence_snapshots (
    id SERIAL PRIMARY KEY,
    speaker_id TEXT NOT NULL,
    data_json JSONB NOT NULL,
    timestamp DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    audio_source TEXT NOT NULL,
    started_at DOUBLE PRECISION NOT NULL,
    ended_at DOUBLE PRECISION,
    metadata_json JSONB DEFAULT '{}'
);

ALTER TABLE sentiment_events ADD COLUMN IF NOT EXISTS session_id TEXT;
ALTER TABLE influence_snapshots ADD COLUMN IF NOT EXISTS session_id TEXT;

CREATE INDEX IF NOT EXISTS idx_sentiment_speaker_ts
    ON sentiment_events (speaker_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_influence_speaker_ts
    ON influence_snapshots (speaker_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_sentiment_session
    ON sentiment_events (session_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_influence_session
    ON influence_snapshots (session_id, timestamp DESC);
"""


class PostgresRepository:
    """SessionRepository implementation using PostgreSQL via asyncpg.

    Stores sentiment events, influence snapshots, and session lifecycle
    data as JSONB. Queries support time-window and session-based filtering.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        """Initialize with database connection settings.

        Args:
            settings: Application settings containing database_url.
        """
        self._database_url = settings.database_url
        self._pool: Any = None  # asyncpg.Pool
        self._ready = False
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Create connection pool and ensure tables exist.

        If a pool already exists, it is closed first to prevent orphaned
        connections. Uses a lock to prevent concurrent initialization.
        """
        async with self._init_lock:
            if self._pool is not None:
                await self._pool.close()
            self._pool = await asyncpg.create_pool(self._database_url)
            async with self._pool.acquire() as conn:
                await conn.execute(CREATE_TABLES_SQL)
            self._ready = True
            logger.info("PostgresRepository initialized")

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
        if not self._ready or self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO sentiment_events "
                "(speaker_id, result_json, timestamp, session_id) "
                "VALUES ($1, $2, $3, $4)",
                speaker_id,
                json.dumps(result),
                timestamp,
                session_id,
            )

    async def store_influence(
        self,
        speaker_id: str,
        influence_data: dict[str, Any],
        timestamp: float,
        *,
        session_id: str | None = None,
    ) -> None:
        """Store an influence score snapshot.

        Args:
            speaker_id: Unique identifier for the speaker.
            influence_data: Influence data as a dictionary.
            timestamp: Unix timestamp of the update.
            session_id: Optional session identifier.
        """
        if not self._ready or self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO influence_snapshots "
                "(speaker_id, data_json, timestamp, session_id) "
                "VALUES ($1, $2, $3, $4)",
                speaker_id,
                json.dumps(influence_data),
                timestamp,
                session_id,
            )

    async def get_sentiment_history(
        self, speaker_id: str, window_s: float = 60.0
    ) -> list[dict[str, Any]]:
        """Retrieve recent sentiment events for a speaker.

        Args:
            speaker_id: Unique identifier for the speaker.
            window_s: Time window in seconds to look back.

        Returns:
            List of sentiment result dictionaries, newest first.
        """
        if not self._ready or self._pool is None:
            return []
        cutoff = time.time() - window_s
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT result_json, timestamp FROM sentiment_events "
                "WHERE speaker_id = $1 AND timestamp >= $2 "
                "ORDER BY timestamp DESC",
                speaker_id,
                cutoff,
            )
        return [json.loads(row["result_json"]) for row in rows]

    async def get_influence_history(
        self, speaker_id: str, window_s: float = 60.0
    ) -> list[dict[str, Any]]:
        """Retrieve recent influence snapshots for a speaker.

        Args:
            speaker_id: Unique identifier for the speaker.
            window_s: Time window in seconds to look back.

        Returns:
            List of influence data dictionaries, newest first.
        """
        if not self._ready or self._pool is None:
            return []
        cutoff = time.time() - window_s
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT data_json, timestamp FROM influence_snapshots "
                "WHERE speaker_id = $1 AND timestamp >= $2 "
                "ORDER BY timestamp DESC",
                speaker_id,
                cutoff,
            )
        return [json.loads(row["data_json"]) for row in rows]

    async def create_session(
        self,
        session_id: str,
        audio_source: str,
        started_at: float,
    ) -> None:
        """Create a new session record.

        Args:
            session_id: Unique session identifier.
            audio_source: Audio source type.
            started_at: Unix timestamp when the session started.
        """
        if not self._ready or self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO sessions (id, audio_source, started_at) "
                "VALUES ($1, $2, $3)",
                session_id,
                audio_source,
                started_at,
            )

    async def end_session(self, session_id: str, ended_at: float) -> None:
        """Mark a session as ended.

        Args:
            session_id: Session identifier to end.
            ended_at: Unix timestamp when the session ended.
        """
        if not self._ready or self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE sessions SET ended_at = $1 WHERE id = $2",
                ended_at,
                session_id,
            )

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve a single session by ID.

        Args:
            session_id: Session identifier.

        Returns:
            Session data dictionary, or None if not found.
        """
        if not self._ready or self._pool is None:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id, audio_source, started_at, ended_at "
                "FROM sessions WHERE id = $1",
                session_id,
            )
        if row is None:
            return None
        return {
            "session_id": row["id"],
            "audio_source": row["audio_source"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
        }

    async def list_sessions(
        self, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """List sessions ordered by most recent first.

        Args:
            limit: Maximum number of sessions to return.
            offset: Number of sessions to skip.

        Returns:
            List of session data dictionaries.
        """
        if not self._ready or self._pool is None:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, audio_source, started_at, ended_at "
                "FROM sessions ORDER BY started_at DESC "
                "LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
        return [
            {
                "session_id": row["id"],
                "audio_source": row["audio_source"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
            }
            for row in rows
        ]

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
        if not self._ready or self._pool is None:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT speaker_id, result_json, timestamp "
                "FROM sentiment_events WHERE session_id = $1 "
                "ORDER BY timestamp ASC LIMIT $2 OFFSET $3",
                session_id,
                limit,
                offset,
            )
        return [
            {
                "speaker_id": row["speaker_id"],
                **json.loads(row["result_json"]),
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]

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
        if not self._ready or self._pool is None:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT speaker_id, data_json, timestamp "
                "FROM influence_snapshots WHERE session_id = $1 "
                "ORDER BY timestamp ASC LIMIT $2 OFFSET $3",
                session_id,
                limit,
                offset,
            )
        return [
            {
                "speaker_id": row["speaker_id"],
                **json.loads(row["data_json"]),
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]

    async def shutdown(self) -> None:
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None
        self._ready = False

    def is_ready(self) -> bool:
        """Check if the pool is initialized.

        Returns:
            True if the repository is ready to store/retrieve data.
        """
        return self._ready
