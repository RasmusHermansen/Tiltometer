"""Tests for influence scoring protocols."""

from __future__ import annotations

from typing import Any

from tiltometer.influence import InfluenceDimension


class TestInfluenceDimensionProtocol:
    """Tests for the InfluenceDimension protocol."""

    def test_conforming_class(self) -> None:
        """A class with all required methods conforms."""

        class MockDimension:
            def dimension_name(self) -> str:
                return "mood_shift"

            def analyze(self, speaker_states: dict[str, Any]) -> dict[str, float]:
                return {"speaker1": 0.5}

        assert isinstance(MockDimension(), InfluenceDimension)

    def test_non_conforming_class(self) -> None:
        """A class missing required methods does not conform."""

        class NotADimension:
            def dimension_name(self) -> str:
                return "test"

        assert not isinstance(NotADimension(), InfluenceDimension)
