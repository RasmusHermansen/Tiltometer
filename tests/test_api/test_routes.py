"""Tests for REST API routes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, PropertyMock

import pytest
from fastapi.testclient import TestClient

from tiltometer.api.app import create_app
from tiltometer.api.routes import SessionState

if TYPE_CHECKING:
    from fastapi import FastAPI

    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus


@pytest.fixture
def test_app(event_bus: EventBus, settings: TiltometerSettings) -> FastAPI:
    """Create a test FastAPI application."""
    return create_app(settings, event_bus)


@pytest.fixture
def client(test_app: FastAPI) -> TestClient:
    """Create a test client."""
    with TestClient(test_app) as c:
        yield c  # type: ignore[misc]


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


class TestSessionsEndpoint:
    """Tests for GET /api/sessions."""

    def test_empty_sessions_list(self, client: TestClient) -> None:
        """Sessions list is empty when no session is started."""
        data = client.get("/api/sessions").json()
        assert data == []

    def test_sessions_includes_live_session(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Sessions list includes the current live session."""
        app = create_app(settings, event_bus)
        with TestClient(app) as c:
            # Simulate session start via event
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "test-sess",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            data = c.get("/api/sessions").json()
            assert len(data) >= 1
            assert data[0]["session_id"] == "test-sess"


class TestSessionAggregationsEndpoint:
    """Tests for GET /api/sessions/{session_id}/aggregations."""

    def test_live_session_aggregation(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Aggregations work for the live session from in-memory data."""
        app = create_app(settings, event_bus)
        with TestClient(app) as c:
            import asyncio

            loop = asyncio.get_event_loop()
            loop.run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "test-agg",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            loop.run_until_complete(
                event_bus.publish(
                    "sentiment.analyzed",
                    {
                        "speaker_id": "user1",
                        "text": "great work today",
                        "emotions": [{"emotion": "joy", "score": 0.9}],
                        "valence": 0.8,
                        "arousal": 0.6,
                        "primary_emotion": "joy",
                        "confidence": 0.95,
                        "timestamp": 1001.0,
                    },
                )
            )
            data = c.get("/api/sessions/test-agg/aggregations").json()
            assert data["session_id"] == "test-agg"
            assert data["total_utterances"] == 1
            assert len(data["word_frequency"]) > 0
            assert len(data["emotion_distribution"]) > 0
            assert len(data["speaker_stats"]) == 1

    def test_nonexistent_session_404(self, client: TestClient) -> None:
        """Aggregation for nonexistent session returns 404."""
        response = client.get("/api/sessions/nonexistent/aggregations")
        assert response.status_code == 404


class TestSessionByIdEndpoint:
    """Tests for GET /api/sessions/{session_id}."""

    def test_nonexistent_session_404(self, client: TestClient) -> None:
        """Nonexistent session returns 404."""
        response = client.get("/api/sessions/nonexistent")
        assert response.status_code == 404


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
        assert len(state.utterances) == 1

    async def test_influence_accumulated(self) -> None:
        """Influence events are accumulated for aggregation."""
        state = SessionState()
        await state.on_influence(
            {
                "speaker_id": "user1",
                "dominance_score": 0.5,
                "timestamp": 1000.0,
            }
        )
        assert len(state.influence_events) == 1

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

    async def test_session_state_reset(self) -> None:
        """SessionState.reset() clears all fields."""
        state = SessionState()
        await state.on_session_started(
            {
                "session_id": "sess-1",
                "timestamp": 1000.0,
                "audio_source": "discord",
            }
        )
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
        await state.on_influence(
            {
                "speaker_id": "user1",
                "dominance_score": 0.5,
                "timestamp": 1000.0,
            }
        )

        state.reset()

        assert state.session_id is None
        assert state.audio_source is None
        assert state.started_at is None
        assert state.is_active is False
        assert len(state.speakers) == 0
        assert len(state.timeline) == 0
        assert len(state.utterances) == 0
        assert len(state.influence_events) == 0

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


class TestSessionStartEndpoint:
    """Tests for POST /api/session/start."""

    def test_start_session_when_active_returns_409(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Starting a session when one is already active returns 409."""
        app = create_app(settings, event_bus)
        with TestClient(app) as c:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "active-sess",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            response = c.post("/api/session/start")
            assert response.status_code == 409

    def test_start_session_returns_session_data(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Starting a session when inactive returns 200 with session data."""
        app = create_app(settings, event_bus)
        with TestClient(app) as c:
            response = c.post("/api/session/start")
            assert response.status_code == 200
            data = response.json()
            assert "session_id" in data
            assert data["action"] == "started"
            assert "timestamp" in data

    def test_start_resets_session_state(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Starting a session clears previous speakers/utterances/timeline."""
        state = SessionState()
        app = create_app(settings, event_bus, session_state=state)
        with TestClient(app) as c:
            import asyncio

            loop = asyncio.get_event_loop()
            # Start initial session
            loop.run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "old-sess",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            # Add some data
            loop.run_until_complete(
                event_bus.publish(
                    "sentiment.analyzed",
                    {
                        "speaker_id": "user1",
                        "text": "test",
                        "emotions": [{"emotion": "joy", "score": 0.9}],
                        "valence": 0.8,
                        "arousal": 0.6,
                        "primary_emotion": "joy",
                        "confidence": 0.95,
                        "timestamp": 1001.0,
                    },
                )
            )
            assert len(state.speakers) > 0

            # Stop, then start a new session
            loop.run_until_complete(
                event_bus.publish(
                    "session.stopped",
                    {"session_id": "old-sess", "timestamp": 1002.0},
                )
            )
            response = c.post("/api/session/start")
            assert response.status_code == 200

            # State should be fresh
            session_data = c.get("/api/session").json()
            assert session_data["speakers"] == []
            assert session_data["is_active"] is True


class TestSessionStopEndpoint:
    """Tests for POST /api/session/stop."""

    def test_stop_session_when_inactive_returns_409(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Stopping a session when none is active returns 409."""
        app = create_app(settings, event_bus)
        with TestClient(app) as c:
            response = c.post("/api/session/stop")
            assert response.status_code == 409

    def test_stop_session_returns_session_data(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Stopping an active session returns 200 with session data."""
        app = create_app(settings, event_bus)
        with TestClient(app) as c:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "stop-test",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            response = c.post("/api/session/stop")
            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == "stop-test"
            assert data["action"] == "stopped"
            assert "timestamp" in data


class TestSessionStopDelegatesToPipeline:
    """Tests for session stop delegating to pipeline_manager."""

    def test_stop_delegates_to_pipeline_manager(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Session stop calls pipeline_manager.stop() when pipeline is running."""
        from tiltometer.pipeline_manager import PipelineManager, PipelineState

        mock_manager = AsyncMock(spec=PipelineManager)
        type(mock_manager).state = PropertyMock(return_value=PipelineState.RUNNING)

        state = SessionState()
        app = create_app(
            settings, event_bus, session_state=state, pipeline_manager=mock_manager
        )

        with TestClient(app) as c:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "delegate-test",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            response = c.post("/api/session/stop")
            assert response.status_code == 200
            mock_manager.stop.assert_awaited_once()

    def test_stop_falls_back_when_pipeline_not_running(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Session stop uses fallback logic when pipeline is not running."""
        from tiltometer.pipeline_manager import PipelineManager, PipelineState

        mock_manager = AsyncMock(spec=PipelineManager)
        type(mock_manager).state = PropertyMock(return_value=PipelineState.IDLE)

        state = SessionState()
        app = create_app(
            settings, event_bus, session_state=state, pipeline_manager=mock_manager
        )

        with TestClient(app) as c:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                event_bus.publish(
                    "session.started",
                    {
                        "session_id": "fallback-test",
                        "timestamp": 1000.0,
                        "audio_source": "file",
                    },
                )
            )
            response = c.post("/api/session/stop")
            assert response.status_code == 200
            # Pipeline manager stop should NOT be called
            mock_manager.stop.assert_not_awaited()


class TestSessionStartDelegatesToPipeline:
    """Tests for session start delegating to pipeline_manager."""

    def test_start_delegates_to_pipeline_manager_when_idle(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Session start calls pipeline_manager.start() when pipeline idle."""
        from tiltometer.pipeline_manager import PipelineManager, PipelineState

        mock_manager = AsyncMock(spec=PipelineManager)
        type(mock_manager).state = PropertyMock(return_value=PipelineState.IDLE)

        state = SessionState()
        app = create_app(
            settings, event_bus, session_state=state, pipeline_manager=mock_manager
        )

        # Pre-populate session state as if manager.start() published the event
        async def fake_start() -> None:
            await event_bus.publish(
                "session.started",
                {
                    "session_id": "pipeline-sess",
                    "timestamp": 2000.0,
                    "audio_source": "microphone",
                },
            )

        mock_manager.start = AsyncMock(side_effect=fake_start)

        with TestClient(app) as c:
            response = c.post("/api/session/start")
            assert response.status_code == 200
            mock_manager.start.assert_awaited_once()
            data = response.json()
            assert data["session_id"] == "pipeline-sess"

    def test_start_falls_back_when_pipeline_running(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Session start uses fallback when pipeline already running."""
        from tiltometer.pipeline_manager import PipelineManager, PipelineState

        mock_manager = AsyncMock(spec=PipelineManager)
        type(mock_manager).state = PropertyMock(return_value=PipelineState.RUNNING)

        state = SessionState()
        app = create_app(
            settings, event_bus, session_state=state, pipeline_manager=mock_manager
        )

        with TestClient(app) as c:
            response = c.post("/api/session/start")
            assert response.status_code == 200
            # Pipeline manager start should NOT be called (it's already running)
            mock_manager.start.assert_not_awaited()
            data = response.json()
            assert data["action"] == "started"
