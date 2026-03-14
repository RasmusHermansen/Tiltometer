"""Tests for InfluenceEngine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tiltometer.influence.engine import InfluenceEngine

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus


def _make_sentiment_event(
    speaker_id: str = "alice",
    valence: float = 0.8,
    timestamp: float = 1000.0,
) -> dict[str, Any]:
    """Build a complete sentiment.analyzed event payload."""
    return {
        "speaker_id": speaker_id,
        "valence": valence,
        "timestamp": timestamp,
        "text": "Test utterance",
        "emotions": [{"emotion": "joy", "score": 0.9}],
        "arousal": 0.7,
        "primary_emotion": "joy",
        "confidence": 0.95,
        "model_name": "test",
    }


class TestInfluenceEngineSubscription:
    """Tests for subscribe/unsubscribe lifecycle."""

    async def test_subscribe_registers(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Engine subscribes to sentiment.analyzed events."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        # Verify by checking internal state: there should be a subscriber
        assert len(event_bus._subscribers["sentiment.analyzed"]) == 1

    async def test_unsubscribe(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Unsubscribe removes the handler from event bus."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()
        assert len(event_bus._subscribers["sentiment.analyzed"]) == 1

        engine.unsubscribe()
        assert len(event_bus._subscribers["sentiment.analyzed"]) == 0


class TestInfluenceEngineSentimentHandling:
    """Tests for sentiment event processing."""

    async def test_handle_sentiment_creates_speaker(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """First sentiment event creates a speaker state entry."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        await event_bus.publish("sentiment.analyzed", _make_sentiment_event())

        assert "alice" in engine._speakers
        assert engine._speakers["alice"].utterance_count == 1

    async def test_handle_sentiment_publishes_influence(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Sentiment event triggers influence.updated publication."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        captured: list[dict[str, Any]] = []

        async def capture(data: dict[str, Any]) -> None:
            captured.append(data)

        event_bus.subscribe("influence.updated", capture)

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )

        assert len(captured) == 1
        assert captured[0]["speaker_id"] == "alice"
        assert "mood_shift_score" in captured[0]
        assert "consistency_score" in captured[0]
        assert "dominance_score" in captured[0]
        assert "polarity" in captured[0]
        assert "timestamp" in captured[0]

    async def test_multiple_speakers(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Each speaker gets independent state tracking."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="bob", valence=-0.5, timestamp=1001.0),
        )

        assert "alice" in engine._speakers
        assert "bob" in engine._speakers
        assert engine._speakers["alice"].valence_ema == 0.8
        assert engine._speakers["bob"].valence_ema == -0.5


class TestInfluenceEngineScoring:
    """Tests for influence score computation."""

    async def test_mood_shift_calculation(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Group valence shift is computed after speaker talks."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        captured: list[dict[str, Any]] = []

        async def capture(data: dict[str, Any]) -> None:
            captured.append(data)

        event_bus.subscribe("influence.updated", capture)

        # Alice speaks first (positive) — no group baseline yet
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )

        # Bob speaks (negative) — group valence before = alice's EMA
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="bob", valence=-0.6, timestamp=1001.0),
        )

        # For Alice's first event: no other speakers → mood_shift = 0
        assert captured[0]["mood_shift_score"] == 0.0

        # For Bob's event: group_before = alice's EMA (0.8),
        # group_after = average of both EMAs
        # mood_shift = group_after - group_before
        assert captured[1]["mood_shift_score"] != 0.0

    async def test_dominance_formula(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Dominance = 0.5*|mood_shift| + 0.3*consistency + 0.2*frequency."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        captured: list[dict[str, Any]] = []

        async def capture(data: dict[str, Any]) -> None:
            captured.append(data)

        event_bus.subscribe("influence.updated", capture)

        # First speaker, first utterance: mood_shift=0, consistency=1.0,
        # frequency = 1/60*60 = 1.0/min, norm_freq = min(1/10, 1) = 0.1
        # dominance = 0.5*0 + 0.3*1.0 + 0.2*0.1 = 0.32
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.5, timestamp=1000.0),
        )

        result = captured[0]
        expected_dominance = 0.5 * 0.0 + 0.3 * 1.0 + 0.2 * 0.1
        assert abs(result["dominance_score"] - expected_dominance) < 1e-9

    async def test_polarity_sign(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Positive mood shift gives +1 polarity, negative gives -1."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        captured: list[dict[str, Any]] = []

        async def capture(data: dict[str, Any]) -> None:
            captured.append(data)

        event_bus.subscribe("influence.updated", capture)

        # Alice sets baseline
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )
        # First speaker: mood_shift=0, polarity=+1 (>= 0)
        assert captured[0]["polarity"] == 1.0

        # Bob shifts mood down
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="bob", valence=-0.9, timestamp=1001.0),
        )
        # Group valence drops → negative mood_shift → polarity = -1
        assert captured[1]["polarity"] == -1.0


class TestInfluenceEngineReset:
    """Tests for InfluenceEngine.reset()."""

    async def test_reset_clears_speakers(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """reset() empties the speaker state dict."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )
        assert len(engine._speakers) == 1

        engine.reset()
        assert len(engine._speakers) == 0

    async def test_reset_clears_group_history(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """reset() empties the group valence history."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )
        assert len(engine._group_valence_history) > 0

        engine.reset()
        assert len(engine._group_valence_history) == 0

    async def test_engine_works_after_reset(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Engine can process events normally after reset."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )
        engine.reset()

        captured: list[dict[str, Any]] = []

        async def capture(data: dict[str, Any]) -> None:
            captured.append(data)

        event_bus.subscribe("influence.updated", capture)

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="bob", valence=0.5, timestamp=2000.0),
        )

        assert len(captured) == 1
        assert captured[0]["speaker_id"] == "bob"
        assert "bob" in engine._speakers


class TestInfluenceEngineGetScores:
    """Tests for get_speaker_scores."""

    async def test_get_speaker_scores(
        self, event_bus: EventBus, settings: TiltometerSettings
    ) -> None:
        """Returns current scores for all tracked speakers."""
        engine = InfluenceEngine(event_bus, settings)
        engine.subscribe()

        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="alice", valence=0.8, timestamp=1000.0),
        )
        await event_bus.publish(
            "sentiment.analyzed",
            _make_sentiment_event(speaker_id="bob", valence=-0.3, timestamp=1001.0),
        )

        scores = engine.get_speaker_scores()

        assert "alice" in scores
        assert "bob" in scores
        assert "consistency_score" in scores["alice"]
        assert "speaking_frequency" in scores["alice"]
        assert "valence_ema" in scores["alice"]
        assert scores["alice"]["valence_ema"] == 0.8
        assert scores["bob"]["valence_ema"] == -0.3
