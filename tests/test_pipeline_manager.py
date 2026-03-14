"""Tests for PipelineManager state machine."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tiltometer.api.routes import SessionState
from tiltometer.pipeline_manager import PipelineManager, PipelineState

if TYPE_CHECKING:
    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus


@pytest.fixture
def session_state() -> SessionState:
    """Fresh session state for each test."""
    return SessionState()


@pytest.fixture
def manager(
    event_bus: EventBus, settings: TiltometerSettings, session_state: SessionState
) -> PipelineManager:
    """PipelineManager with test settings."""
    return PipelineManager(event_bus, settings, session_state)


class TestPipelineStateTransitions:
    """Tests for pipeline state machine transitions."""

    def test_initial_state_is_idle(self, manager: PipelineManager) -> None:
        """Manager starts in IDLE state."""
        assert manager.state == PipelineState.IDLE

    def test_error_is_none_initially(self, manager: PipelineManager) -> None:
        """No error on fresh manager."""
        assert manager.error is None

    def test_detail_is_none_initially(self, manager: PipelineManager) -> None:
        """No detail on fresh manager."""
        assert manager.detail is None

    @patch("tiltometer.pipeline_manager.FasterWhisperEngine")
    @patch("tiltometer.pipeline_manager.HuggingFaceAnalyzer")
    @patch("tiltometer.pipeline_manager.MicrophoneAudioSource")
    @patch("tiltometer.pipeline_manager.AudioPipeline")
    @patch("tiltometer.pipeline_manager.TranscriptionWorker")
    @patch("tiltometer.pipeline_manager.NullRepository")
    @patch("tiltometer.pipeline_manager.InfluenceEngine")
    async def test_start_transitions_to_running(
        self,
        mock_influence: MagicMock,
        mock_repo: MagicMock,
        mock_worker: MagicMock,
        mock_pipeline: MagicMock,
        mock_mic: MagicMock,
        mock_analyzer: MagicMock,
        mock_engine: MagicMock,
        manager: PipelineManager,
        settings: TiltometerSettings,
    ) -> None:
        """Start transitions IDLE -> STARTING -> RUNNING."""
        settings.audio_source = "microphone"

        # Mock all async methods
        mock_engine.return_value.initialize = AsyncMock()
        mock_engine.return_value.shutdown = AsyncMock()
        mock_analyzer.return_value.initialize = AsyncMock()
        mock_analyzer.return_value.shutdown = AsyncMock()
        mock_analyzer.return_value.analyze = AsyncMock()
        mock_worker.return_value.start = AsyncMock()
        mock_worker.return_value.stop = AsyncMock()
        mock_repo.return_value.initialize = AsyncMock()
        mock_repo.return_value.create_session = AsyncMock()
        mock_repo.return_value.shutdown = AsyncMock()
        mock_repo.return_value.end_session = AsyncMock()
        mock_influence.return_value.subscribe = MagicMock()
        mock_influence.return_value.unsubscribe = MagicMock()

        await manager.start()
        assert manager.state == PipelineState.RUNNING

    async def test_start_when_running_raises(self, manager: PipelineManager) -> None:
        """Starting when not IDLE raises RuntimeError."""
        manager._state = PipelineState.RUNNING
        with pytest.raises(RuntimeError, match="Cannot start"):
            await manager.start()

    async def test_stop_when_idle_raises(self, manager: PipelineManager) -> None:
        """Stopping when IDLE raises RuntimeError."""
        with pytest.raises(RuntimeError, match="Cannot stop"):
            await manager.stop()

    async def test_start_error_sets_error_state(
        self,
        manager: PipelineManager,
        settings: TiltometerSettings,
    ) -> None:
        """Failed start transitions to ERROR state."""
        settings.audio_source = "invalid_source"
        with pytest.raises(ValueError):
            await manager.start()
        assert manager.state == PipelineState.ERROR
        assert manager.error is not None


class TestPipelineStateEvents:
    """Tests for pipeline state change events."""

    async def test_state_change_publishes_event(
        self, manager: PipelineManager, event_bus: EventBus
    ) -> None:
        """Setting state publishes PIPELINE_STATE_CHANGED event."""
        received: list[dict[str, object]] = []

        async def on_event(data: dict[str, object]) -> None:
            received.append(data)

        from tiltometer.events import PIPELINE_STATE_CHANGED

        event_bus.subscribe(PIPELINE_STATE_CHANGED, on_event)
        await manager._set_state(PipelineState.STARTING, detail="Loading...")
        assert len(received) == 1
        assert received[0]["state"] == "starting"
        assert received[0]["detail"] == "Loading..."

    async def test_error_state_includes_error_message(
        self, manager: PipelineManager, event_bus: EventBus
    ) -> None:
        """ERROR state event includes error message."""
        received: list[dict[str, object]] = []

        async def on_event(data: dict[str, object]) -> None:
            received.append(data)

        from tiltometer.events import PIPELINE_STATE_CHANGED

        event_bus.subscribe(PIPELINE_STATE_CHANGED, on_event)
        await manager._set_state(
            PipelineState.ERROR, error="boom", detail="Start failed"
        )
        assert received[0]["error"] == "boom"


class TestPipelineSettings:
    """Tests for settings update via PipelineManager."""

    def test_update_settings_when_idle(
        self, manager: PipelineManager, settings: TiltometerSettings
    ) -> None:
        """Settings can be updated when IDLE."""
        manager.update_settings({"audio_source": "microphone"})
        assert settings.audio_source == "microphone"

    def test_update_settings_when_running_raises(
        self, manager: PipelineManager
    ) -> None:
        """Settings cannot be updated when RUNNING."""
        manager._state = PipelineState.RUNNING
        with pytest.raises(RuntimeError, match="Cannot update"):
            manager.update_settings({"audio_source": "microphone"})

    def test_update_settings_when_error_allowed(
        self, manager: PipelineManager, settings: TiltometerSettings
    ) -> None:
        """Settings can be updated in ERROR state (to fix config)."""
        manager._state = PipelineState.ERROR
        manager.update_settings({"audio_source": "microphone"})
        assert settings.audio_source == "microphone"

    def test_get_config_returns_dict(self, manager: PipelineManager) -> None:
        """get_config returns a dict with expected keys."""
        config = manager.get_config()
        assert "audio_source" in config
        assert "whisper_model_size" in config
        assert "whisper_device" in config

    def test_unknown_setting_ignored(self, manager: PipelineManager) -> None:
        """Unknown setting keys are silently ignored."""
        manager.update_settings({"nonexistent_setting": "value"})
        # Should not raise


class TestFileOverride:
    """Tests for CLI --file override."""

    def test_set_file_override(self, manager: PipelineManager) -> None:
        """set_file_override stores path and speaker_id."""
        manager.set_file_override("/tmp/test.wav", speaker_id="bob")
        assert manager._file_path == "/tmp/test.wav"
        assert manager._speaker_id == "bob"
