"""Shared test fixtures for Tiltometer."""

import pytest

from tiltometer.config import TiltometerSettings
from tiltometer.events import EventBus


@pytest.fixture
def event_bus() -> EventBus:
    """Fresh EventBus instance for each test."""
    return EventBus()


@pytest.fixture
def settings() -> TiltometerSettings:
    """Default settings for testing (no YAML file, no env vars)."""
    return TiltometerSettings()
