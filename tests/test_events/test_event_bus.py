"""Tests for the EventBus."""

from typing import Any
from unittest.mock import AsyncMock

from tiltometer.events import (
    INFLUENCE_UPDATED,
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    SESSION_STOPPED,
    EventBus,
)


async def test_subscribe_and_publish(event_bus: EventBus) -> None:
    received: list[dict[str, Any]] = []

    async def handler(data: dict[str, Any]) -> None:
        received.append(data)

    event_bus.subscribe(SENTIMENT_ANALYZED, handler)
    await event_bus.publish(SENTIMENT_ANALYZED, {"value": 42})

    assert len(received) == 1
    assert received[0] == {"value": 42}


async def test_multiple_subscribers(event_bus: EventBus) -> None:
    call_count = 0

    async def handler_a(data: dict[str, Any]) -> None:
        nonlocal call_count
        call_count += 1

    async def handler_b(data: dict[str, Any]) -> None:
        nonlocal call_count
        call_count += 1

    event_bus.subscribe(SENTIMENT_ANALYZED, handler_a)
    event_bus.subscribe(SENTIMENT_ANALYZED, handler_b)
    await event_bus.publish(SENTIMENT_ANALYZED, {})

    assert call_count == 2


async def test_no_cross_event_leakage(event_bus: EventBus) -> None:
    received: list[str] = []

    async def handler(data: dict[str, Any]) -> None:
        received.append(data["event"])

    event_bus.subscribe(SENTIMENT_ANALYZED, handler)
    await event_bus.publish(INFLUENCE_UPDATED, {"event": "wrong"})

    assert received == []


async def test_unsubscribe(event_bus: EventBus) -> None:
    mock = AsyncMock()
    event_bus.subscribe(SESSION_STARTED, mock)
    event_bus.unsubscribe(SESSION_STARTED, mock)
    await event_bus.publish(SESSION_STARTED, {})

    mock.assert_not_called()


async def test_publish_exception_does_not_propagate(event_bus: EventBus) -> None:
    async def bad_handler(data: dict[str, Any]) -> None:
        raise RuntimeError("boom")

    good_mock = AsyncMock()
    event_bus.subscribe(SESSION_STOPPED, bad_handler)
    event_bus.subscribe(SESSION_STOPPED, good_mock)
    await event_bus.publish(SESSION_STOPPED, {"ok": True})

    good_mock.assert_called_once_with({"ok": True})


async def test_publish_concurrent(event_bus: EventBus) -> None:
    received: list[int] = []

    async def handler_a(data: dict[str, Any]) -> None:
        received.append(1)

    async def handler_b(data: dict[str, Any]) -> None:
        received.append(2)

    event_bus.subscribe(SENTIMENT_ANALYZED, handler_a)
    event_bus.subscribe(SENTIMENT_ANALYZED, handler_b)
    await event_bus.publish_concurrent(SENTIMENT_ANALYZED, {})

    assert sorted(received) == [1, 2]


async def test_publish_concurrent_exception_isolated(event_bus: EventBus) -> None:
    async def bad(data: dict[str, Any]) -> None:
        raise ValueError("fail")

    good_mock = AsyncMock()
    event_bus.subscribe(SENTIMENT_ANALYZED, bad)
    event_bus.subscribe(SENTIMENT_ANALYZED, good_mock)
    await event_bus.publish_concurrent(SENTIMENT_ANALYZED, {"x": 1})

    good_mock.assert_called_once_with({"x": 1})


def test_event_type_constants() -> None:
    assert SENTIMENT_ANALYZED == "sentiment.analyzed"
    assert INFLUENCE_UPDATED == "influence.updated"
    assert SESSION_STARTED == "session.started"
    assert SESSION_STOPPED == "session.stopped"
