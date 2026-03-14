"""Tests for FastAPI application factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI

from tiltometer.api.app import create_app

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus


@pytest.fixture
def app(event_bus: EventBus, settings: TiltometerSettings) -> FastAPI:
    """Create a FastAPI app for testing."""
    return create_app(settings, event_bus)


class TestCreateApp:
    """Tests for the create_app factory function."""

    def test_returns_fastapi_instance(self, app: FastAPI) -> None:
        """create_app returns a FastAPI instance."""
        assert isinstance(app, FastAPI)

    def test_app_has_health_route(self, app: FastAPI) -> None:
        """App includes the /api/health route."""
        routes = [route.path for route in app.routes]
        assert "/api/health" in routes

    def test_app_has_websocket_route(self, app: FastAPI) -> None:
        """App includes the /ws WebSocket route."""
        routes = [route.path for route in app.routes]
        assert "/ws" in routes

    def test_app_has_session_route(self, app: FastAPI) -> None:
        """App includes the /api/session route."""
        routes = [route.path for route in app.routes]
        assert "/api/session" in routes

    def test_app_metadata(self, app: FastAPI) -> None:
        """App has correct metadata."""
        assert app.title == "Tiltometer"
        assert app.version == "0.1.0"
