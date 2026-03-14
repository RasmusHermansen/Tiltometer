"""REST API routes for the Tiltometer API."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from fastapi import APIRouter

from tiltometer.api.schemas import (
    EmotionScoreSchema,
    HealthSchema,
    SessionSchema,
    SpeakerSchema,
    TimelinePointSchema,
)
from tiltometer.events import (
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    SESSION_STOPPED,
    EventBus,
)

MAX_TIMELINE_POINTS = 500


class SessionState:
    """In-memory state tracking for the current session.

    Updated via EventBus subscriptions. Provides data for REST endpoints.
    """

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.audio_source: str | None = None
        self.started_at: float | None = None
        self.is_active: bool = False
        self.speakers: dict[str, SpeakerSchema] = {}
        self.timeline: deque[TimelinePointSchema] = deque(maxlen=MAX_TIMELINE_POINTS)
        self.start_time: float = time.time()

    async def on_sentiment(self, data: dict[str, Any]) -> None:
        """Update speaker state from sentiment event.

        Args:
            data: Sentiment event payload.
        """
        sid = data["speaker_id"]
        emotions = [
            EmotionScoreSchema(emotion=e["emotion"], score=e["score"])
            for e in data.get("emotions", [])
        ]
        self.speakers[sid] = SpeakerSchema(
            speaker_id=sid,
            emotions=emotions,
            valence=data.get("valence", 0.0),
            arousal=data.get("arousal", 0.0),
            primary_emotion=data.get("primary_emotion"),
        )
        self.timeline.append(
            TimelinePointSchema(
                timestamp=data.get("timestamp", time.time()),
                speaker_id=sid,
                valence=data.get("valence", 0.0),
                primary_emotion=data.get("primary_emotion", "neutral"),
            )
        )

    async def on_session_started(self, data: dict[str, Any]) -> None:
        """Handle session.started event.

        Args:
            data: Session started event payload.
        """
        self.session_id = data.get("session_id")
        self.audio_source = data.get("audio_source")
        self.started_at = data.get("timestamp")
        self.is_active = True

    async def on_session_stopped(self, data: dict[str, Any]) -> None:
        """Handle session.stopped event.

        Args:
            data: Session stopped event payload.
        """
        self.is_active = False


def create_router(event_bus: EventBus, state: SessionState) -> APIRouter:
    """Create the API router with all REST endpoints.

    Args:
        event_bus: Event bus for subscribing to state updates.
        state: Session state container.

    Returns:
        Configured APIRouter with all endpoints.
    """
    router = APIRouter(prefix="/api")

    # Subscribe to events
    event_bus.subscribe(SENTIMENT_ANALYZED, state.on_sentiment)
    event_bus.subscribe(SESSION_STARTED, state.on_session_started)
    event_bus.subscribe(SESSION_STOPPED, state.on_session_stopped)

    @router.get("/health", response_model=HealthSchema)
    async def health() -> HealthSchema:
        """Health check endpoint."""
        return HealthSchema(
            status="ok",
            uptime_s=time.time() - state.start_time,
            speakers_active=len(state.speakers),
        )

    @router.get("/session", response_model=SessionSchema)
    async def get_session() -> SessionSchema:
        """Get current session info."""
        return SessionSchema(
            session_id=state.session_id,
            audio_source=state.audio_source,
            started_at=state.started_at,
            is_active=state.is_active,
            speakers=list(state.speakers.values()),
        )

    @router.get("/session/speakers", response_model=list[SpeakerSchema])
    async def get_speakers() -> list[SpeakerSchema]:
        """Get all active speakers."""
        return list(state.speakers.values())

    @router.get("/session/timeline", response_model=list[TimelinePointSchema])
    async def get_timeline() -> list[TimelinePointSchema]:
        """Get session timeline data."""
        return list(state.timeline)

    return router
