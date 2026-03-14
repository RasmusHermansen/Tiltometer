"""Tests for persistence protocols."""

from __future__ import annotations

from typing import Any

from tiltometer.persistence.protocol import SessionRepository


class TestSessionRepositoryProtocol:
    """Tests for the SessionRepository protocol."""

    def test_conforming_class(self) -> None:
        """A class with all required methods conforms."""

        class MockRepository:
            async def initialize(self) -> None:
                pass

            async def store_sentiment(
                self,
                speaker_id: str,
                result: dict[str, Any],
                timestamp: float,
                *,
                session_id: str | None = None,
            ) -> None:
                pass

            async def store_influence(
                self,
                speaker_id: str,
                influence_data: dict[str, Any],
                timestamp: float,
                *,
                session_id: str | None = None,
            ) -> None:
                pass

            async def get_sentiment_history(
                self,
                speaker_id: str,
                window_s: float = 60.0,
            ) -> list[dict[str, Any]]:
                return []

            async def get_influence_history(
                self,
                speaker_id: str,
                window_s: float = 60.0,
            ) -> list[dict[str, Any]]:
                return []

            async def create_session(
                self,
                session_id: str,
                audio_source: str,
                started_at: float,
            ) -> None:
                pass

            async def end_session(self, session_id: str, ended_at: float) -> None:
                pass

            async def get_session(self, session_id: str) -> dict[str, Any] | None:
                return None

            async def list_sessions(
                self, limit: int = 50, offset: int = 0
            ) -> list[dict[str, Any]]:
                return []

            async def get_session_sentiment(
                self, session_id: str
            ) -> list[dict[str, Any]]:
                return []

            async def get_session_influence(
                self, session_id: str
            ) -> list[dict[str, Any]]:
                return []

            async def shutdown(self) -> None:
                pass

            def is_ready(self) -> bool:
                return True

        assert isinstance(MockRepository(), SessionRepository)

    def test_non_conforming_class(self) -> None:
        """A class missing required methods does not conform."""

        class NotARepository:
            async def initialize(self) -> None:
                pass

        assert not isinstance(NotARepository(), SessionRepository)
