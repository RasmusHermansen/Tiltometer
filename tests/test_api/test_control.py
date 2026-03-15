"""Tests for pipeline control REST endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tiltometer.api.app import create_app
from tiltometer.api.routes import SessionState
from tiltometer.pipeline_manager import PipelineManager, PipelineState

if TYPE_CHECKING:
    from fastapi import FastAPI

    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus


@pytest.fixture
def session_state() -> SessionState:
    """Fresh session state."""
    return SessionState()


@pytest.fixture
def manager(
    event_bus: EventBus, settings: TiltometerSettings, session_state: SessionState
) -> PipelineManager:
    """PipelineManager for testing."""
    return PipelineManager(event_bus, settings, session_state)


@pytest.fixture
def control_app(
    event_bus: EventBus,
    settings: TiltometerSettings,
    session_state: SessionState,
    manager: PipelineManager,
) -> FastAPI:
    """FastAPI app with pipeline control routes."""
    return create_app(
        settings,
        event_bus,
        session_state=session_state,
        pipeline_manager=manager,
    )


@pytest.fixture
def client(control_app: FastAPI) -> TestClient:
    """Test client with control routes."""
    with TestClient(control_app) as c:
        yield c  # type: ignore[misc]


class TestPipelineStateEndpoint:
    """Tests for GET /api/pipeline/state."""

    def test_returns_idle_initially(self, client: TestClient) -> None:
        """Pipeline state is idle on startup."""
        resp = client.get("/api/pipeline/state")
        assert resp.status_code == 200
        data = resp.json()
        assert data["state"] == "idle"
        assert data["error"] is None

    def test_reflects_current_state(
        self, client: TestClient, manager: PipelineManager
    ) -> None:
        """Endpoint reflects the manager's current state."""
        manager._state = PipelineState.RUNNING
        resp = client.get("/api/pipeline/state")
        assert resp.json()["state"] == "running"


class TestPipelineConfigEndpoints:
    """Tests for GET/PUT /api/pipeline/config."""

    def test_get_config(self, client: TestClient) -> None:
        """Returns current pipeline configuration."""
        resp = client.get("/api/pipeline/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "audio_source" in data
        assert "whisper_model_size" in data

    def test_put_config_when_idle(
        self, client: TestClient, settings: TiltometerSettings
    ) -> None:
        """Config update succeeds when pipeline is idle."""
        resp = client.put(
            "/api/pipeline/config",
            json={"audio_source": "microphone"},
        )
        assert resp.status_code == 200
        assert resp.json()["audio_source"] == "microphone"
        assert settings.audio_source == "microphone"

    def test_put_config_when_running_returns_409(
        self, client: TestClient, manager: PipelineManager
    ) -> None:
        """Config update returns 409 when pipeline is running."""
        manager._state = PipelineState.RUNNING
        resp = client.put(
            "/api/pipeline/config",
            json={"audio_source": "microphone"},
        )
        assert resp.status_code == 409

    def test_put_config_partial_update(
        self, client: TestClient, settings: TiltometerSettings
    ) -> None:
        """Partial config update only changes specified fields."""
        original_model = settings.whisper_model_size
        resp = client.put(
            "/api/pipeline/config",
            json={"audio_source": "microphone"},
        )
        assert resp.status_code == 200
        assert resp.json()["whisper_model_size"] == original_model


class TestPipelineStartEndpoint:
    """Tests for POST /api/pipeline/start."""

    def test_start_when_idle_returns_starting(self, client: TestClient) -> None:
        """Start returns 200 with 'starting' state."""
        resp = client.post("/api/pipeline/start")
        assert resp.status_code == 200
        assert resp.json()["state"] == "starting"

    def test_start_when_running_returns_409(
        self, client: TestClient, manager: PipelineManager
    ) -> None:
        """Start returns 409 when pipeline is already running."""
        manager._state = PipelineState.RUNNING
        resp = client.post("/api/pipeline/start")
        assert resp.status_code == 409

    def test_start_when_starting_returns_409(
        self, client: TestClient, manager: PipelineManager
    ) -> None:
        """Start returns 409 when pipeline is starting."""
        manager._state = PipelineState.STARTING
        resp = client.post("/api/pipeline/start")
        assert resp.status_code == 409


class TestPipelineStopEndpoint:
    """Tests for POST /api/pipeline/stop."""

    def test_stop_when_running_returns_stopping(
        self, client: TestClient, manager: PipelineManager
    ) -> None:
        """Stop returns 200 with 'stopping' state when running."""
        manager._state = PipelineState.RUNNING
        resp = client.post("/api/pipeline/stop")
        assert resp.status_code == 200
        assert resp.json()["state"] == "stopping"

    def test_stop_when_idle_returns_409(self, client: TestClient) -> None:
        """Stop returns 409 when pipeline is idle."""
        resp = client.post("/api/pipeline/stop")
        assert resp.status_code == 409

    def test_stop_when_starting_returns_409(
        self, client: TestClient, manager: PipelineManager
    ) -> None:
        """Stop returns 409 when pipeline is starting."""
        manager._state = PipelineState.STARTING
        resp = client.post("/api/pipeline/stop")
        assert resp.status_code == 409


class TestDevicesEndpoint:
    """Tests for GET /api/devices."""

    @patch("tiltometer.api.control._query_devices")
    def test_returns_device_list(
        self, mock_query: MagicMock, client: TestClient
    ) -> None:
        """Returns list of audio devices."""
        mock_query.return_value = [
            MagicMock(
                index=0,
                name="Test Mic",
                max_input_channels=2,
                default_samplerate=44100.0,
                is_default=True,
            )
        ]
        # The mock returns MagicMock objects, not DeviceInfo — need proper dicts
        from tiltometer.api.schemas import DeviceInfo

        mock_query.return_value = [
            DeviceInfo(
                index=0,
                name="Test Mic",
                max_input_channels=2,
                default_samplerate=44100.0,
                is_default=True,
            )
        ]
        resp = client.get("/api/devices")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["name"] == "Test Mic"
        assert data[0]["is_default"] is True

    @patch("tiltometer.api.control._query_devices", side_effect=Exception("No audio"))
    def test_returns_empty_on_error(
        self, mock_query: MagicMock, client: TestClient
    ) -> None:
        """Returns empty list when device query fails."""
        resp = client.get("/api/devices")
        assert resp.status_code == 200
        assert resp.json() == []


class TestModelsEndpoint:
    """Tests for GET /api/models."""

    def test_returns_model_options(self, client: TestClient) -> None:
        """Returns available model options."""
        resp = client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "whisper_models" in data
        assert "large-v3-turbo" in data["whisper_models"]
        assert "cpu" in data["whisper_devices"]
        assert "microphone" in data["audio_sources"]
        assert "discord" in data["audio_sources"]

    def test_returns_ser_models(self, client: TestClient) -> None:
        """Returns SER model options."""
        resp = client.get("/api/models")
        assert resp.status_code == 200
        data = resp.json()
        assert "ser_models" in data
        assert len(data["ser_models"]) >= 1
        assert "wav2vec2" in data["ser_models"][0]


class TestSERConfigRoundTrip:
    """Tests for SER fields in pipeline config."""

    def test_config_includes_ser_fields(self, client: TestClient) -> None:
        """GET config includes SER fields with defaults."""
        resp = client.get("/api/pipeline/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "ser_enabled" in data
        assert data["ser_enabled"] is False
        assert "ser_model_name" in data
        assert "ser_device" in data
        assert "ser_fusion_alpha" in data

    def test_update_ser_enabled(
        self, client: TestClient, settings: TiltometerSettings
    ) -> None:
        """Can enable SER via config update."""
        resp = client.put(
            "/api/pipeline/config",
            json={"ser_enabled": True, "ser_fusion_alpha": 0.75},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ser_enabled"] is True
        assert data["ser_fusion_alpha"] == 0.75
