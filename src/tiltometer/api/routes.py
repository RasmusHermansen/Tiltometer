"""REST API routes for the Tiltometer API."""

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from tiltometer.api.schemas import (
    EmotionDistributionItemSchema,
    EmotionScoreSchema,
    HealthSchema,
    InfluenceSummaryItemSchema,
    SessionAggregationSchema,
    SessionControlResponse,
    SessionSchema,
    SessionSummarySchema,
    SpeakerSchema,
    SpeakerStatsSchema,
    TimelinePointSchema,
    WordFrequencyItemSchema,
)
from tiltometer.events import (
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    SESSION_STOPPED,
    EventBus,
)
from tiltometer.persistence.aggregations import (
    compute_emotion_distribution,
    compute_influence_summary,
    compute_speaker_stats,
    compute_word_frequency,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tiltometer.influence.engine import InfluenceEngine
    from tiltometer.persistence.protocol import SessionRepository
    from tiltometer.pipeline_manager import PipelineManager

MAX_TIMELINE_POINTS = 500
MAX_UTTERANCES = 10_000
MAX_INFLUENCE_EVENTS = 10_000


class SessionState:
    """In-memory state tracking for the current session.

    Updated via EventBus subscriptions. Provides data for REST endpoints.
    Accumulates utterances for in-memory aggregation of the live session.
    """

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.audio_source: str | None = None
        self.started_at: float | None = None
        self.is_active: bool = False
        self.speakers: dict[str, SpeakerSchema] = {}
        self.timeline: deque[TimelinePointSchema] = deque(maxlen=MAX_TIMELINE_POINTS)
        self.start_time: float = time.time()
        self.utterances: deque[dict[str, Any]] = deque(maxlen=MAX_UTTERANCES)
        self.influence_events: deque[dict[str, Any]] = deque(
            maxlen=MAX_INFLUENCE_EVENTS
        )

    def reset(self) -> None:
        """Clear all session data for a fresh start.

        Replaces collections rather than clearing in-place to prevent
        dict-changed-during-iteration if a concurrent handler holds a
        reference to the old collection.
        """
        self.session_id = None
        self.audio_source = None
        self.started_at = None
        self.is_active = False
        self.speakers = {}
        self.timeline = deque(maxlen=MAX_TIMELINE_POINTS)
        self.utterances = deque(maxlen=MAX_UTTERANCES)
        self.influence_events = deque(maxlen=MAX_INFLUENCE_EVENTS)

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
        self.utterances.append(data)

    async def on_influence(self, data: dict[str, Any]) -> None:
        """Accumulate influence event for aggregation.

        Args:
            data: Influence event payload.
        """
        self.influence_events.append(data)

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


def _build_aggregation(
    session_id: str,
    sentiment_events: Sequence[dict[str, Any]],
    influence_events: Sequence[dict[str, Any]],
) -> SessionAggregationSchema:
    """Build aggregation response from raw event lists.

    Args:
        session_id: Session identifier.
        sentiment_events: List of sentiment event dicts.
        influence_events: List of influence event dicts.

    Returns:
        Aggregation schema with computed metrics.
    """
    word_freq = compute_word_frequency(sentiment_events)
    emotion_dist = compute_emotion_distribution(sentiment_events)
    speaker_stats = compute_speaker_stats(sentiment_events)
    influence_summary = compute_influence_summary(influence_events)

    return SessionAggregationSchema(
        session_id=session_id,
        total_utterances=len(sentiment_events),
        word_frequency=[
            WordFrequencyItemSchema(word=w, count=c) for w, c in word_freq[:50]
        ],
        emotion_distribution=[
            EmotionDistributionItemSchema(emotion=e, proportion=p)
            for e, p in emotion_dist.items()
        ],
        speaker_stats=[
            SpeakerStatsSchema(
                speaker_id=sid,
                utterance_count=int(s["utterance_count"]),
                avg_valence=float(s["avg_valence"]),
                dominant_emotion=s.get("dominant_emotion"),
            )
            for sid, s in speaker_stats.items()
        ],
        influence_summary=[
            InfluenceSummaryItemSchema(
                speaker_id=str(i["speaker_id"]),
                avg_dominance=float(i["avg_dominance"]),
                avg_mood_shift=float(i["avg_mood_shift"]),
                avg_consistency=float(i["avg_consistency"]),
                polarity=float(i["polarity"]),
            )
            for i in influence_summary
        ],
    )


def create_router(
    event_bus: EventBus,
    state: SessionState,
    repo: SessionRepository | None = None,
    influence_engine: InfluenceEngine | None = None,
    audio_source_name: str = "unknown",
    pipeline_manager: PipelineManager | None = None,
) -> APIRouter:
    """Create the API router with all REST endpoints.

    Args:
        event_bus: Event bus for subscribing to state updates.
        state: Session state container.
        repo: Optional session repository for historical queries.
        influence_engine: Optional influence engine to reset on new session.
        audio_source_name: Name of the audio source for session metadata.
        pipeline_manager: Optional pipeline manager for lifecycle control.

    Returns:
        Configured APIRouter with all endpoints.
    """
    router = APIRouter(prefix="/api")

    # Subscribe to events
    event_bus.subscribe(SENTIMENT_ANALYZED, state.on_sentiment)
    event_bus.subscribe(SESSION_STARTED, state.on_session_started)
    event_bus.subscribe(SESSION_STOPPED, state.on_session_stopped)

    from tiltometer.events import INFLUENCE_UPDATED

    event_bus.subscribe(INFLUENCE_UPDATED, state.on_influence)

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

    @router.get("/sessions", response_model=list[SessionSummarySchema])
    async def list_sessions(
        limit: int = 50, offset: int = 0
    ) -> list[SessionSummarySchema]:
        """List all sessions, most recent first."""
        sessions: list[SessionSummarySchema] = []

        # Include current live session at the top
        if state.session_id and state.started_at:
            duration = time.time() - state.started_at if state.is_active else None
            sessions.append(
                SessionSummarySchema(
                    session_id=state.session_id,
                    audio_source=state.audio_source,
                    started_at=state.started_at,
                    ended_at=None if state.is_active else state.started_at,
                    duration_s=duration,
                )
            )

        # Add historical sessions from persistence
        if repo is not None and repo.is_ready():
            stored = await repo.list_sessions(limit=limit, offset=offset)
            for s in stored:
                # Skip current session (already included above)
                if s["session_id"] == state.session_id:
                    continue
                started = float(s["started_at"])
                ended = s.get("ended_at")
                duration = float(ended) - started if ended else None
                sessions.append(
                    SessionSummarySchema(
                        session_id=s["session_id"],
                        audio_source=s.get("audio_source"),
                        started_at=started,
                        ended_at=float(ended) if ended else None,
                        duration_s=duration,
                    )
                )

        return sessions

    @router.get("/sessions/{session_id}", response_model=SessionSummarySchema)
    async def get_session_by_id(session_id: str) -> SessionSummarySchema:
        """Get a single session by ID."""
        # Check if it's the current live session
        if session_id == state.session_id and state.started_at:
            duration = time.time() - state.started_at if state.is_active else None
            return SessionSummarySchema(
                session_id=state.session_id,
                audio_source=state.audio_source,
                started_at=state.started_at,
                ended_at=None if state.is_active else state.started_at,
                duration_s=duration,
            )

        # Look up in persistence
        if repo is not None and repo.is_ready():
            s = await repo.get_session(session_id)
            if s is not None:
                started = float(s["started_at"])
                ended = s.get("ended_at")
                duration = float(ended) - started if ended else None
                return SessionSummarySchema(
                    session_id=s["session_id"],
                    audio_source=s.get("audio_source"),
                    started_at=started,
                    ended_at=float(ended) if ended else None,
                    duration_s=duration,
                )

        raise HTTPException(status_code=404, detail="Session not found")

    @router.get(
        "/sessions/{session_id}/aggregations",
        response_model=SessionAggregationSchema,
    )
    async def get_session_aggregations(
        session_id: str,
    ) -> SessionAggregationSchema:
        """Get aggregated analytics for a session."""
        # Current live session — use in-memory data
        if session_id == state.session_id:
            return _build_aggregation(
                session_id, state.utterances, state.influence_events
            )

        # Historical session — query persistence
        if repo is not None and repo.is_ready():
            s = await repo.get_session(session_id)
            if s is not None:
                sentiment = await repo.get_session_sentiment(session_id)
                influence = await repo.get_session_influence(session_id)
                return _build_aggregation(session_id, sentiment, influence)

        raise HTTPException(status_code=404, detail="Session not found")

    @router.post("/session/start", response_model=SessionControlResponse)
    async def start_session() -> SessionControlResponse:
        """Start a new session, resetting all state.

        If a pipeline_manager is available and idle, delegates to it
        (which creates the session and starts the pipeline). Otherwise
        creates a session-only start for multi-session within a running
        pipeline.
        """
        if state.is_active:
            raise HTTPException(status_code=409, detail="Session already active")

        # Delegate to pipeline manager when available and idle
        if pipeline_manager is not None:
            from tiltometer.pipeline_manager import PipelineState

            if pipeline_manager.state in (PipelineState.IDLE, PipelineState.ERROR):
                await pipeline_manager.start()
                # manager.start() publishes SESSION_STARTED and creates the session
                return SessionControlResponse(
                    session_id=state.session_id or "",
                    action="started",
                    timestamp=state.started_at or time.time(),
                )

        # Fallback: session-only start (pipeline already running or no manager)
        new_id = uuid4().hex
        now = time.time()

        # Reset accumulated state
        state.reset()
        if influence_engine is not None:
            influence_engine.reset()

        # Persist new session
        if repo is not None and repo.is_ready():
            await repo.create_session(new_id, audio_source_name, now)

        # Publish event (triggers state.on_session_started + WS broadcast)
        await event_bus.publish(
            SESSION_STARTED,
            {
                "session_id": new_id,
                "timestamp": now,
                "audio_source": audio_source_name,
            },
        )

        return SessionControlResponse(
            session_id=new_id, action="started", timestamp=now
        )

    @router.post("/session/stop", response_model=SessionControlResponse)
    async def stop_session() -> SessionControlResponse:
        """Stop the current session.

        If a pipeline_manager is available and running, delegates to it
        (which stops the pipeline and publishes SESSION_STOPPED). Otherwise
        does a session-only stop.
        """
        if not state.is_active:
            raise HTTPException(status_code=409, detail="No active session")

        session_id = state.session_id or ""
        now = time.time()

        # Delegate to pipeline manager when available and running
        if pipeline_manager is not None:
            from tiltometer.pipeline_manager import PipelineState

            if pipeline_manager.state == PipelineState.RUNNING:
                await pipeline_manager.stop()
                # manager.stop() -> _shutdown_components publishes SESSION_STOPPED
                return SessionControlResponse(
                    session_id=session_id, action="stopped", timestamp=now
                )

        # Fallback: session-only stop (no pipeline manager or pipeline not running)
        # Persist session end
        if repo is not None and repo.is_ready():
            await repo.end_session(session_id, now)

        # Publish event (triggers state.on_session_stopped + WS broadcast)
        await event_bus.publish(
            SESSION_STOPPED,
            {
                "session_id": session_id,
                "timestamp": now,
            },
        )

        return SessionControlResponse(
            session_id=session_id, action="stopped", timestamp=now
        )

    return router
