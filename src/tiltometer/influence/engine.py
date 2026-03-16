"""Influence engine that scores speaker impact on group sentiment."""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from tiltometer.events import INFLUENCE_UPDATED, SENTIMENT_ANALYZED, EventBus
from tiltometer.influence.state import SpeakerInfluenceState

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings

logger = logging.getLogger(__name__)


class InfluenceEngine:
    """Computes per-speaker influence scores from sentiment events.

    Subscribes to sentiment.analyzed events on the EventBus, tracks
    per-speaker state, and publishes influence.updated events with
    mood_shift, consistency, dominance, and polarity scores.
    """

    def __init__(self, event_bus: EventBus, settings: TiltometerSettings) -> None:
        """Initialize the influence engine.

        Args:
            event_bus: Event bus for subscribing and publishing events.
            settings: Application settings with influence parameters.
        """
        self._event_bus = event_bus
        self._ema_alpha = settings.influence_ema_alpha
        self._window_s = settings.influence_window_s
        self._speakers: dict[str, SpeakerInfluenceState] = {}
        self._group_valence_history: deque[tuple[float, float]] = deque()

    def reset(self) -> None:
        """Clear all speaker state and group history for a new session."""
        self._speakers.clear()
        self._group_valence_history = deque()

    def subscribe(self) -> None:
        """Subscribe to sentiment events on the event bus."""
        self._event_bus.subscribe(SENTIMENT_ANALYZED, self._handle_sentiment)

    def unsubscribe(self) -> None:
        """Unsubscribe from sentiment events."""
        self._event_bus.unsubscribe(SENTIMENT_ANALYZED, self._handle_sentiment)

    async def _handle_sentiment(self, data: dict[str, Any]) -> None:
        """Handle a sentiment.analyzed event.

        Args:
            data: Sentiment event payload with speaker_id, valence,
                and timestamp fields.
        """
        speaker_id: str = data["speaker_id"]
        valence: float = data["valence"]
        timestamp: float = data.get("timestamp", time.time())

        # Get or create speaker state
        if speaker_id not in self._speakers:
            self._speakers[speaker_id] = SpeakerInfluenceState(speaker_id=speaker_id)

        state = self._speakers[speaker_id]

        # Capture group valence BEFORE this speaker's update
        group_valence_before = self._compute_group_valence(exclude=speaker_id)

        # Update speaker state
        state.update(valence, timestamp, self._ema_alpha)
        state.prune_history(timestamp, self._window_s)

        # Track group valence history
        self._group_valence_history.append((timestamp, valence))
        self._prune_group_history(timestamp)

        # Compute group valence AFTER this speaker's update
        group_valence_after = self._compute_group_valence(exclude=None)

        # Compute influence scores
        # group_valence_after is never None here (speaker was just updated),
        # but we guard for mypy's benefit.
        mood_shift = (
            group_valence_after - group_valence_before
            if group_valence_before is not None and group_valence_after is not None
            else 0.0
        )
        consistency = state.get_consistency()
        frequency = state.get_speaking_frequency(self._window_s)
        # Normalize frequency to 0-1 range (cap at ~10 utterances/min)
        norm_frequency = min(frequency / 10.0, 1.0)

        dominance = 0.5 * abs(mood_shift) + 0.3 * consistency + 0.2 * norm_frequency
        polarity = 1.0 if mood_shift >= 0 else -1.0

        # Publish influence event
        payload: dict[str, Any] = {
            "speaker_id": speaker_id,
            "mood_shift_score": mood_shift,
            "consistency_score": consistency,
            "dominance_score": dominance,
            "polarity": polarity,
            "timestamp": timestamp,
        }
        if "session_id" in data:
            payload["session_id"] = data["session_id"]
        await self._event_bus.publish(INFLUENCE_UPDATED, payload)

    def _compute_group_valence(self, exclude: str | None) -> float | None:
        """Compute average valence EMA across all speakers.

        Args:
            exclude: Speaker ID to exclude, or None for all speakers.

        Returns:
            Average valence EMA, or None if no speakers have data.
        """
        speakers = [
            s
            for sid, s in self._speakers.items()
            if sid != exclude and s.utterance_count > 0
        ]
        if not speakers:
            return None
        return sum(s.valence_ema for s in speakers) / len(speakers)

    def _prune_group_history(self, current_time: float) -> None:
        """Remove group valence entries older than window.

        Args:
            current_time: Current unix timestamp.
        """
        cutoff = current_time - self._window_s
        while (
            self._group_valence_history and self._group_valence_history[0][0] < cutoff
        ):
            self._group_valence_history.popleft()

    def get_speaker_scores(self) -> dict[str, dict[str, float]]:
        """Get current influence scores for all speakers.

        Returns:
            Mapping of speaker_id to score dict with keys:
            consistency_score, speaking_frequency, valence_ema.
        """
        result: dict[str, dict[str, float]] = {}
        for sid, state in self._speakers.items():
            result[sid] = {
                "consistency_score": state.get_consistency(),
                "speaking_frequency": state.get_speaking_frequency(self._window_s),
                "valence_ema": state.valence_ema,
            }
        return result
