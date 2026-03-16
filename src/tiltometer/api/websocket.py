"""WebSocket connection management and event broadcasting."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from starlette.websockets import WebSocketDisconnect

from tiltometer.events import (
    AUDIO_ACTIVITY,
    INFLUENCE_UPDATED,
    PIPELINE_STATE_CHANGED,
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    SESSION_STOPPED,
    EventBus,
)

if TYPE_CHECKING:
    from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages WebSocket connections and broadcasts events.

    Subscribes to EventBus events and forwards them to all connected
    WebSocket clients as JSON messages.
    """

    def __init__(self, event_bus: EventBus) -> None:
        self._event_bus = event_bus
        self._connections: set[WebSocket] = set()

    def subscribe(self) -> None:
        """Subscribe to relevant events on the event bus."""
        self._event_bus.subscribe(SENTIMENT_ANALYZED, self._on_sentiment)
        self._event_bus.subscribe(INFLUENCE_UPDATED, self._on_influence)
        self._event_bus.subscribe(AUDIO_ACTIVITY, self._on_audio_activity)
        self._event_bus.subscribe(SESSION_STARTED, self._on_session_started)
        self._event_bus.subscribe(SESSION_STOPPED, self._on_session_stopped)
        self._event_bus.subscribe(PIPELINE_STATE_CHANGED, self._on_pipeline_state)

    def unsubscribe(self) -> None:
        """Unsubscribe from events."""
        self._event_bus.unsubscribe(SENTIMENT_ANALYZED, self._on_sentiment)
        self._event_bus.unsubscribe(INFLUENCE_UPDATED, self._on_influence)
        self._event_bus.unsubscribe(AUDIO_ACTIVITY, self._on_audio_activity)
        self._event_bus.unsubscribe(SESSION_STARTED, self._on_session_started)
        self._event_bus.unsubscribe(SESSION_STOPPED, self._on_session_stopped)
        self._event_bus.unsubscribe(PIPELINE_STATE_CHANGED, self._on_pipeline_state)

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a WebSocket connection.

        Args:
            websocket: The WebSocket connection to accept and track.
        """
        await websocket.accept()
        self._connections.add(websocket)
        logger.info("WebSocket connected, total: %d", len(self._connections))

    async def disconnect(self, websocket: WebSocket) -> None:
        """Remove a WebSocket connection.

        Args:
            websocket: The WebSocket connection to remove.
        """
        self._connections.discard(websocket)
        logger.info("WebSocket disconnected, total: %d", len(self._connections))

    async def broadcast(self, message: dict[str, Any]) -> None:
        """Send a JSON message to all connected clients.

        Args:
            message: Dictionary to serialize as JSON and send.
        """
        text = json.dumps(message)
        disconnected: list[WebSocket] = []
        for ws in self._connections:
            try:
                await asyncio.wait_for(ws.send_text(text), timeout=5.0)
            except (
                ConnectionError,
                OSError,
                RuntimeError,
                WebSocketDisconnect,
                TimeoutError,
            ) as exc:
                logger.warning("WebSocket send failed: %s", exc)
                disconnected.append(ws)
        for ws in disconnected:
            self._connections.discard(ws)

    async def _on_sentiment(self, data: dict[str, Any]) -> None:
        """Handle sentiment.analyzed events."""
        await self.broadcast({"type": "sentiment", "data": data})

    async def _on_influence(self, data: dict[str, Any]) -> None:
        """Handle influence.updated events."""
        await self.broadcast({"type": "influence", "data": data})

    async def _on_audio_activity(self, data: dict[str, Any]) -> None:
        """Handle audio.activity events."""
        await self.broadcast({"type": "audio_activity", "data": data})

    async def _on_session_started(self, data: dict[str, Any]) -> None:
        """Handle session.started events."""
        await self.broadcast({"type": "session_started", "data": data})

    async def _on_session_stopped(self, data: dict[str, Any]) -> None:
        """Handle session.stopped events."""
        await self.broadcast({"type": "session_stopped", "data": data})

    async def _on_pipeline_state(self, data: dict[str, Any]) -> None:
        """Handle pipeline.state_changed events."""
        await self.broadcast({"type": "pipeline_state", "data": data})

    @property
    def connection_count(self) -> int:
        """Return the number of active WebSocket connections."""
        return len(self._connections)
