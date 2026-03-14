"""Tests for SpeakerInfluenceState."""

from __future__ import annotations

from collections import deque

from tiltometer.influence.state import SpeakerInfluenceState


class TestSpeakerInfluenceStateCreation:
    """Tests for default construction values."""

    def test_creation(self) -> None:
        """Default values are correct after construction."""
        state = SpeakerInfluenceState(speaker_id="alice")

        assert state.speaker_id == "alice"
        assert state.valence_ema == 0.0
        assert state.valence_history == deque()
        assert state.utterance_count == 0
        assert state.last_spoke_at == 0.0


class TestSpeakerInfluenceStateUpdate:
    """Tests for the update method."""

    def test_update_first_reading(self) -> None:
        """First update sets EMA directly to valence (no smoothing)."""
        state = SpeakerInfluenceState(speaker_id="alice")

        state.update(valence=0.7, timestamp=100.0, ema_alpha=0.3)

        assert state.valence_ema == 0.7
        assert state.utterance_count == 1
        assert state.last_spoke_at == 100.0
        assert len(state.valence_history) == 1
        assert state.valence_history[0] == (100.0, 0.7)

    def test_update_ema(self) -> None:
        """Subsequent readings use EMA formula: alpha*new + (1-alpha)*old."""
        state = SpeakerInfluenceState(speaker_id="alice")
        alpha = 0.3

        # First reading: EMA = 0.8
        state.update(valence=0.8, timestamp=100.0, ema_alpha=alpha)
        assert state.valence_ema == 0.8

        # Second reading: EMA = 0.3 * (-0.2) + 0.7 * 0.8 = -0.06 + 0.56 = 0.5
        state.update(valence=-0.2, timestamp=101.0, ema_alpha=alpha)
        expected = alpha * (-0.2) + (1 - alpha) * 0.8
        assert state.valence_ema == expected
        assert state.utterance_count == 2
        assert state.last_spoke_at == 101.0


class TestSpeakerInfluenceStatePruneHistory:
    """Tests for the prune_history method."""

    def test_prune_history(self) -> None:
        """Old entries are removed, recent entries are kept."""
        state = SpeakerInfluenceState(speaker_id="alice")
        alpha = 0.3

        state.update(valence=0.5, timestamp=10.0, ema_alpha=alpha)
        state.update(valence=0.6, timestamp=50.0, ema_alpha=alpha)
        state.update(valence=0.7, timestamp=90.0, ema_alpha=alpha)

        # Window of 60s from t=100 means cutoff at t=40
        state.prune_history(current_time=100.0, window_s=60.0)

        # Only entries at t=50 and t=90 should remain
        assert len(state.valence_history) == 2
        timestamps = [t for t, _ in state.valence_history]
        assert timestamps == [50.0, 90.0]


class TestSpeakerInfluenceStateConsistency:
    """Tests for the get_consistency method."""

    def test_consistency_stable(self) -> None:
        """Same valence repeatedly gives high consistency (close to 1.0)."""
        state = SpeakerInfluenceState(speaker_id="alice")
        alpha = 0.3

        for i in range(5):
            state.update(valence=0.5, timestamp=100.0 + i, ema_alpha=alpha)

        consistency = state.get_consistency()
        # stdev of identical values is 0, so 1/(1+0) = 1.0
        assert consistency == 1.0

    def test_consistency_volatile(self) -> None:
        """Wildly varying valence gives low consistency."""
        state = SpeakerInfluenceState(speaker_id="alice")
        alpha = 0.3

        # Alternate between extremes
        for i in range(6):
            v = 1.0 if i % 2 == 0 else -1.0
            state.update(valence=v, timestamp=100.0 + i, ema_alpha=alpha)

        consistency = state.get_consistency()
        # stdev of [1, -1, 1, -1, 1, -1] is ~1.095
        # consistency = 1 / (1 + 1.095) ≈ 0.477
        assert consistency < 0.5

    def test_consistency_insufficient_data(self) -> None:
        """With fewer than 2 data points, consistency is 1.0."""
        state = SpeakerInfluenceState(speaker_id="alice")

        # No data
        assert state.get_consistency() == 1.0

        # One data point
        state.update(valence=0.5, timestamp=100.0, ema_alpha=0.3)
        assert state.get_consistency() == 1.0


class TestSpeakerInfluenceStateSpeakingFrequency:
    """Tests for the get_speaking_frequency method."""

    def test_speaking_frequency(self) -> None:
        """Correct utterances per minute calculation."""
        state = SpeakerInfluenceState(speaker_id="alice")
        alpha = 0.3

        # 6 utterances in a 60s window = 6 per minute
        for i in range(6):
            state.update(valence=0.5, timestamp=100.0 + i * 10, ema_alpha=alpha)

        freq = state.get_speaking_frequency(window_s=60.0)
        assert freq == 6.0  # 6 entries / 60s * 60 = 6.0/min

    def test_speaking_frequency_zero_window(self) -> None:
        """Zero window returns 0.0 to avoid division by zero."""
        state = SpeakerInfluenceState(speaker_id="alice")
        state.update(valence=0.5, timestamp=100.0, ema_alpha=0.3)

        assert state.get_speaking_frequency(window_s=0.0) == 0.0
