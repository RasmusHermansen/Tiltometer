"""Per-speaker influence tracking state."""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field


@dataclass
class SpeakerInfluenceState:
    """Tracks per-speaker influence metrics over a sliding window.

    Maintains an exponential moving average (EMA) of valence and a
    history of recent valence values for statistical analysis.

    Attributes:
        speaker_id: Unique identifier for the speaker.
        valence_ema: Exponentially weighted moving average of valence.
        valence_history: Recent (timestamp, valence) pairs.
        utterance_count: Number of utterances in the current window.
        last_spoke_at: Unix timestamp of the speaker's last utterance.
    """

    speaker_id: str
    valence_ema: float = 0.0
    valence_history: deque[tuple[float, float]] = field(default_factory=deque)
    utterance_count: int = 0
    last_spoke_at: float = 0.0

    def update(self, valence: float, timestamp: float, ema_alpha: float) -> None:
        """Update state with a new valence reading.

        Args:
            valence: New valence value (-1.0 to 1.0).
            timestamp: Unix timestamp of this reading.
            ema_alpha: EMA smoothing factor (0 < alpha <= 1).
        """
        if self.utterance_count == 0:
            self.valence_ema = valence  # first reading: no smoothing
        else:
            self.valence_ema = ema_alpha * valence + (1 - ema_alpha) * self.valence_ema
        self.valence_history.append((timestamp, valence))
        self.utterance_count += 1
        self.last_spoke_at = timestamp

    def prune_history(self, current_time: float, window_s: float) -> None:
        """Remove history entries older than the window.

        Args:
            current_time: Current unix timestamp.
            window_s: Window size in seconds.
        """
        cutoff = current_time - window_s
        while self.valence_history and self.valence_history[0][0] < cutoff:
            self.valence_history.popleft()

    def get_consistency(self) -> float:
        """Compute consistency score: 1 / (1 + stdev(valence_history)).

        Higher scores mean more consistent sentiment. Returns 1.0 if
        fewer than 2 data points (can't compute stdev).
        """
        values = [v for _, v in self.valence_history]
        if len(values) < 2:
            return 1.0
        return 1.0 / (1.0 + statistics.stdev(values))

    def get_speaking_frequency(self, window_s: float) -> float:
        """Compute normalized speaking frequency.

        Returns utterances per minute within the window.

        Args:
            window_s: Window size in seconds.
        """
        if window_s <= 0:
            return 0.0
        return (len(self.valence_history) / window_s) * 60.0
