"""Async event bus for decoupling the analysis pipeline from delivery."""

import asyncio
import logging
from collections import defaultdict
from collections.abc import Callable, Coroutine
from typing import Any

logger = logging.getLogger(__name__)

# Event type constants
SENTIMENT_ANALYZED = "sentiment.analyzed"
INFLUENCE_UPDATED = "influence.updated"
SESSION_STARTED = "session.started"
SESSION_STOPPED = "session.stopped"
AUDIO_ACTIVITY = "audio.activity"
PIPELINE_STATE_CHANGED = "pipeline.state_changed"

type EventCallback = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


class EventBus:
    """Simple async callback-based pub/sub event bus."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[EventCallback]] = defaultdict(list)

    def subscribe(self, event_type: str, callback: EventCallback) -> None:
        """Register an async callback for an event type."""
        self._subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: str, callback: EventCallback) -> None:
        """Remove a callback for an event type."""
        try:
            self._subscribers[event_type].remove(callback)
        except ValueError:
            logger.warning(
                "Callback %s not found for event %s (already unsubscribed?)",
                getattr(callback, "__qualname__", repr(callback)),
                event_type,
            )

    async def publish(self, event_type: str, data: dict[str, Any]) -> None:
        """Emit an event to all subscribers. Exceptions are logged, not raised."""
        for callback in self._subscribers[event_type]:
            try:
                await callback(data)
            except Exception:
                logger.exception(
                    "Error in subscriber %s for event %s",
                    callback.__qualname__,
                    event_type,
                )

    async def publish_concurrent(self, event_type: str, data: dict[str, Any]) -> None:
        """Emit an event to all subscribers concurrently via gather."""
        subscribers = list(self._subscribers[event_type])
        tasks = [asyncio.create_task(cb(data)) for cb in subscribers]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.exception(
                    "Error in subscriber %s for event %s",
                    subscribers[i].__qualname__,
                    event_type,
                    exc_info=result,
                )
