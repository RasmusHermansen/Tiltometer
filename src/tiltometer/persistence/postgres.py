"""PostgreSQL persistence repository using asyncpg."""

from __future__ import annotations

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

CREATE INDEX IF NOT EXISTS idx_sentiment_speaker_ts
    ON sentiment_events (speaker_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_influence_speaker_ts
    ON influence_snapshots (speaker_id, timestamp DESC);
"""


class PostgresRepository:
    """SessionRepository implementation using PostgreSQL via asyncpg.

    Stores sentiment events and influence snapshots as JSONB.
    Queries support time-window filtering for history retrieval.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        """Initialize with database connection settings.

        Args:
            settings: Application settings containing database_url.
        """
        self._database_url = settings.database_url
        self._pool: Any = None  # asyncpg.Pool
        self._ready = False

    async def initialize(self) -> None:
        """Create connection pool and ensure tables exist.

        If a pool already exists, it is closed first to prevent orphaned
        connections.
        """
        if self._pool is not None:
            await self._pool.close()
        self._pool = await asyncpg.create_pool(self._database_url)
        async with self._pool.acquire() as conn:
            await conn.execute(CREATE_TABLES_SQL)
        self._ready = True
        logger.info("PostgresRepository initialized")

    async def store_sentiment(
        self, speaker_id: str, result: dict[str, Any], timestamp: float
    ) -> None:
        """Store a sentiment analysis result.

        Args:
            speaker_id: Unique identifier for the speaker.
            result: Sentiment data as a dictionary.
            timestamp: Unix timestamp of the analysis.
        """
        if not self._ready or self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO sentiment_events "
                "(speaker_id, result_json, timestamp) VALUES ($1, $2, $3)",
                speaker_id,
                json.dumps(result),
                timestamp,
            )

    async def store_influence(
        self, speaker_id: str, influence_data: dict[str, Any], timestamp: float
    ) -> None:
        """Store an influence score snapshot.

        Args:
            speaker_id: Unique identifier for the speaker.
            influence_data: Influence data as a dictionary.
            timestamp: Unix timestamp of the update.
        """
        if not self._ready or self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO influence_snapshots "
                "(speaker_id, data_json, timestamp) VALUES ($1, $2, $3)",
                speaker_id,
                json.dumps(influence_data),
                timestamp,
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
