"""Tests for WebSocket connection manager."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from tiltometer.api.websocket import ConnectionManager

if TYPE_CHECKING:
    from tiltometer.events import EventBus


@pytest.fixture
def manager(event_bus: EventBus) -> ConnectionManager:
    """Create a ConnectionManager with a fresh EventBus."""
    return ConnectionManager(event_bus)


def _mock_websocket() -> MagicMock:
    """Create a mock WebSocket object."""
    ws = MagicMock()
    ws.accept = AsyncMock()
    ws.send_text = AsyncMock()
    return ws


class TestConnectionManager:
    """Tests for ConnectionManager."""

    async def test_connect_adds_to_set(self, manager: ConnectionManager) -> None:
        """Connecting a WebSocket increases connection count."""
        ws = _mock_websocket()
        await manager.connect(ws)
        assert manager.connection_count == 1
        ws.accept.assert_awaited_once()

    async def test_disconnect_removes_from_set(
        self, manager: ConnectionManager
    ) -> None:
        """Disconnecting a WebSocket decreases connection count."""
        ws = _mock_websocket()
        await manager.connect(ws)
        assert manager.connection_count == 1
        await manager.disconnect(ws)
        assert manager.connection_count == 0

    async def test_broadcast_sends_to_all(self, manager: ConnectionManager) -> None:
        """Broadcast sends JSON to all connected clients."""
        ws1 = _mock_websocket()
        ws2 = _mock_websocket()
        await manager.connect(ws1)
        await manager.connect(ws2)

        message: dict[str, Any] = {"type": "test", "data": "hello"}
        await manager.broadcast(message)

        ws1.send_text.assert_awaited_once()
        ws2.send_text.assert_awaited_once()

    async def test_broadcast_removes_failed_connections(
        self, manager: ConnectionManager
    ) -> None:
        """Failed sends during broadcast remove the broken connection."""
        ws_good = _mock_websocket()
        ws_bad = _mock_websocket()
        ws_bad.send_text = AsyncMock(side_effect=RuntimeError("closed"))

        await manager.connect(ws_good)
        await manager.connect(ws_bad)
        assert manager.connection_count == 2

        await manager.broadcast({"type": "test"})

        # Bad connection was removed
        assert manager.connection_count == 1

    async def test_connection_count_property(self, manager: ConnectionManager) -> None:
        """connection_count reflects actual connections."""
        assert manager.connection_count == 0
        ws1 = _mock_websocket()
        ws2 = _mock_websocket()
        await manager.connect(ws1)
        assert manager.connection_count == 1
        await manager.connect(ws2)
        assert manager.connection_count == 2

    async def test_subscribe_and_event_broadcast(
        self, manager: ConnectionManager, event_bus: EventBus
    ) -> None:
        """Subscribing wires events to broadcast."""
        manager.subscribe()
        ws = _mock_websocket()
        await manager.connect(ws)

        await event_bus.publish(
            "sentiment.analyzed",
            {"speaker_id": "user1", "valence": 0.5},
        )

        ws.send_text.assert_awaited_once()
        # Verify the broadcast message format
        import json

        call_args = ws.send_text.call_args[0][0]
        msg = json.loads(call_args)
        assert msg["type"] == "sentiment"
        assert msg["data"]["speaker_id"] == "user1"

        manager.unsubscribe()

    async def test_audio_activity_event_broadcast(
        self, manager: ConnectionManager, event_bus: EventBus
    ) -> None:
        """Audio activity events are broadcast to connected clients."""
        manager.subscribe()
        ws = _mock_websocket()
        await manager.connect(ws)

        await event_bus.publish(
            "audio.activity",
            {
                "speaker_id": "user1",
                "rms_level": 0.42,
                "is_speech": True,
                "timestamp": 1000.0,
            },
        )

        ws.send_text.assert_awaited_once()
        import json

        call_args = ws.send_text.call_args[0][0]
        msg = json.loads(call_args)
        assert msg["type"] == "audio_activity"
        assert msg["data"]["speaker_id"] == "user1"
        assert msg["data"]["rms_level"] == 0.42
        assert msg["data"]["is_speech"] is True

        manager.unsubscribe()

    async def test_session_started_broadcast(
        self, manager: ConnectionManager, event_bus: EventBus
    ) -> None:
        """SESSION_STARTED events are broadcast to connected clients."""
        manager.subscribe()
        ws = _mock_websocket()
        await manager.connect(ws)

        await event_bus.publish(
            "session.started",
            {
                "session_id": "new-sess",
                "timestamp": 1000.0,
                "audio_source": "file",
            },
        )

        ws.send_text.assert_awaited_once()
        import json

        call_args = ws.send_text.call_args[0][0]
        msg = json.loads(call_args)
        assert msg["type"] == "session_started"
        assert msg["data"]["session_id"] == "new-sess"

        manager.unsubscribe()

    async def test_session_stopped_broadcast(
        self, manager: ConnectionManager, event_bus: EventBus
    ) -> None:
        """SESSION_STOPPED events are broadcast to connected clients."""
        manager.subscribe()
        ws = _mock_websocket()
        await manager.connect(ws)

        await event_bus.publish(
            "session.stopped",
            {
                "session_id": "end-sess",
                "timestamp": 2000.0,
            },
        )

        ws.send_text.assert_awaited_once()
        import json

        call_args = ws.send_text.call_args[0][0]
        msg = json.loads(call_args)
        assert msg["type"] == "session_stopped"
        assert msg["data"]["session_id"] == "end-sess"

        manager.unsubscribe()
