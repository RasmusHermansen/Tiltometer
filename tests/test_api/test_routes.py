"""Tests for REST API routes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from tiltometer.api.app import create_app
from tiltometer.api.routes import SessionState

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus


@pytest.fixture
def test_app(event_bus: EventBus, settings: TiltometerSettings) -> FastAPI:  # noqa: F821
    """Create a test FastAPI application."""
    return create_app(settings, event_bus)


@pytest.fixture
def client(test_app: FastAPI) -> TestClient:  # noqa: F821
    """Create a test client."""
    with TestClient(test_app) as c:
        yield c


class TestHealthEndpoint:
    """Tests for GET /api/health."""

    def test_returns_200(self, client: TestClient) -> None:
        """Health endpoint returns 200 OK."""
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_returns_ok_status(self, client: TestClient) -> None:
        """Health endpoint returns status ok."""
        data = client.get("/api/health").json()
        assert data["status"] == "ok"
        assert data["speakers_active"] == 0
        assert data["uptime_s"] >= 0


class TestSessionEndpoint:
    """Tests for GET /api/session."""

    def test_empty_session(self, client: TestClient) -> None:
        """Session endpoint returns empty session when nothing started."""
        data = client.get("/api/session").json()
        assert data["session_id"] is None
        assert data["is_active"] is False
        assert data["speakers"] == []


class TestSpeakersEndpoint:
    """Tests for GET /api/session/speakers."""

    def test_empty_speakers(self, client: TestClient) -> None:
        """Speakers endpoint returns empty list initially."""
        data = client.get("/api/session/speakers").json()
        assert data == []


class TestTimelineEndpoint:
    """Tests for GET /api/session/timeline."""

    def test_empty_timeline(self, client: TestClient) -> None:
        """Timeline endpoint returns empty list initially."""
        data = client.get("/api/session/timeline").json()
        assert data == []


class TestSessionState:
    """Tests for SessionState event handling."""

    async def test_sentiment_updates_speaker(self) -> None:
        """Publishing a sentiment event updates speaker state."""
        state = SessionState()
        await state.on_sentiment(
            {
                "speaker_id": "user1",
                "text": "hello",
                "emotions": [{"emotion": "joy", "score": 0.9}],
                "valence": 0.8,
                "arousal": 0.6,
                "primary_emotion": "joy",
                "confidence": 0.95,
                "timestamp": 1000.0,
            }
        )
        assert "user1" in state.speakers
        assert state.speakers["user1"].valence == 0.8
        assert state.speakers["user1"].primary_emotion == "joy"
        assert len(state.timeline) == 1

    async def test_session_started(self) -> None:
        """Session started event updates state."""
        state = SessionState()
        await state.on_session_started(
            {
                "session_id": "sess-1",
                "timestamp": 1000.0,
                "audio_source": "discord",
            }
        )
        assert state.session_id == "sess-1"
        assert state.is_active is True
        assert state.audio_source == "discord"

    async def test_session_stopped(self) -> None:
        """Session stopped event marks session inactive."""
        state = SessionState()
        await state.on_session_started(
            {
                "session_id": "sess-1",
                "timestamp": 1000.0,
                "audio_source": "discord",
            }
        )
        await state.on_session_stopped(
            {
                "session_id": "sess-1",
                "timestamp": 1001.0,
                "reason": "user_request",
            }
        )
        assert state.is_active is False

    async def test_sentiment_updates_via_event_bus(self, event_bus: EventBus) -> None:
        """Publishing sentiment event via event bus updates session state."""
        state = SessionState()
        event_bus.subscribe("sentiment.analyzed", state.on_sentiment)

        await event_bus.publish(
            "sentiment.analyzed",
            {
                "speaker_id": "user2",
                "text": "great",
                "emotions": [{"emotion": "joy", "score": 0.7}],
                "valence": 0.6,
                "arousal": 0.5,
                "primary_emotion": "joy",
                "confidence": 0.88,
                "timestamp": 2000.0,
            },
        )
        assert "user2" in state.speakers
