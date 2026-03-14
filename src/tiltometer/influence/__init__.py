"""Influence scoring protocol and package exports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from tiltometer.influence.state import SpeakerInfluenceState


@runtime_checkable
class InfluenceDimension(Protocol):
    """Protocol for a single dimension of influence scoring.

    Each dimension computes one aspect of speaker influence
    (e.g., mood shift, consistency, dominance). The engine
    aggregates scores from all registered dimensions.
    """

    def dimension_name(self) -> str:
        """Return the name of this influence dimension.

        Returns:
            Human-readable dimension name (e.g., "mood_shift").
        """
        ...

    def analyze(
        self, speaker_states: dict[str, SpeakerInfluenceState]
    ) -> dict[str, float]:
        """Compute influence scores for all speakers along this dimension.

        Args:
            speaker_states: Mapping of speaker ID to their current
                influence tracking state.

        Returns:
            Mapping of speaker ID to computed score for this dimension.
        """
        ...


from tiltometer.influence.engine import InfluenceEngine  # noqa: E402
from tiltometer.influence.state import SpeakerInfluenceState  # noqa: E402

__all__ = [
    "InfluenceDimension",
    "InfluenceEngine",
    "SpeakerInfluenceState",
]
