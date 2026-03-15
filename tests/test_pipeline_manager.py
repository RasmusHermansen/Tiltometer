"""Tests for PipelineManager state machine."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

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


class TestSERPipeline:
    """Tests for SER-enabled pipeline startup."""

    @patch("tiltometer.pipeline_manager.FasterWhisperEngine")
    @patch("tiltometer.pipeline_manager.HuggingFaceAnalyzer")
    @patch("tiltometer.pipeline_manager.Wav2Vec2EmotionAnalyzer")
    @patch("tiltometer.pipeline_manager.MicrophoneAudioSource")
    @patch("tiltometer.pipeline_manager.AudioPipeline")
    @patch("tiltometer.pipeline_manager.TranscriptionWorker")
    @patch("tiltometer.pipeline_manager.NullRepository")
    @patch("tiltometer.pipeline_manager.InfluenceEngine")
    async def test_ser_enabled_creates_fused_analyzer(
        self,
        mock_influence: MagicMock,
        mock_repo: MagicMock,
        mock_worker: MagicMock,
        mock_pipeline: MagicMock,
        mock_mic: MagicMock,
        mock_ser: MagicMock,
        mock_analyzer: MagicMock,
        mock_engine: MagicMock,
        manager: PipelineManager,
        settings: TiltometerSettings,
    ) -> None:
        """SER-enabled pipeline creates and initializes Wav2Vec2EmotionAnalyzer."""
        settings.audio_source = "microphone"
        settings.ser_enabled = True

        # Mock all async methods
        mock_engine.return_value.initialize = AsyncMock()
        mock_engine.return_value.shutdown = AsyncMock()
        mock_analyzer.return_value.initialize = AsyncMock()
        mock_analyzer.return_value.shutdown = AsyncMock()
        mock_analyzer.return_value.analyze = AsyncMock()
        mock_ser.return_value.initialize = AsyncMock()
        mock_ser.return_value.shutdown = AsyncMock()
        mock_ser.return_value.analyze_audio = AsyncMock()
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
        mock_ser.return_value.initialize.assert_called_once()
        assert manager._ser_analyzer is not None
        assert manager._fused_analyzer is not None

    @patch("tiltometer.pipeline_manager.FasterWhisperEngine")
    @patch("tiltometer.pipeline_manager.HuggingFaceAnalyzer")
    @patch("tiltometer.pipeline_manager.MicrophoneAudioSource")
    @patch("tiltometer.pipeline_manager.AudioPipeline")
    @patch("tiltometer.pipeline_manager.TranscriptionWorker")
    @patch("tiltometer.pipeline_manager.NullRepository")
    @patch("tiltometer.pipeline_manager.InfluenceEngine")
    async def test_ser_disabled_no_fused_analyzer(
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
        """SER-disabled pipeline does not create SER analyzer."""
        settings.audio_source = "microphone"
        settings.ser_enabled = False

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
        assert manager._ser_analyzer is None
        assert manager._fused_analyzer is None

    def test_get_config_includes_ser_fields(self, manager: PipelineManager) -> None:
        """get_config returns SER-related fields."""
        config = manager.get_config()
        assert "ser_enabled" in config
        assert "ser_model_name" in config
        assert "ser_device" in config
        assert "ser_fusion_alpha" in config


class TestPipelineTaskDoneCallback:
    """Tests for pipeline task done-callback and health monitoring."""

    def test_done_callback_skips_cancelled_task(self, manager: PipelineManager) -> None:
        """Cancelled tasks are silently ignored by the callback."""
        task = Mock(spec=asyncio.Task)
        task.cancelled.return_value = True
        # Should not raise or schedule anything
        manager._on_pipeline_task_done(task)
        task.exception.assert_not_called()

    async def test_handle_pipeline_failure_transitions_to_error(
        self,
        manager: PipelineManager,
        event_bus: EventBus,
    ) -> None:
        """Pipeline failure transitions state to ERROR."""
        manager._state = PipelineState.RUNNING
        await manager._handle_pipeline_failure("RuntimeError: boom")
        assert manager.state == PipelineState.ERROR
        assert manager.error == "RuntimeError: boom"
        assert manager.detail == "Pipeline crashed"

    async def test_handle_pipeline_failure_skips_if_stopping(
        self, manager: PipelineManager
    ) -> None:
        """Failure handler is a no-op if already STOPPING (race with stop())."""
        manager._state = PipelineState.STOPPING
        await manager._handle_pipeline_failure("RuntimeError: boom")
        # State should remain STOPPING, not change to ERROR
        assert manager.state == PipelineState.STOPPING

    async def test_handle_pipeline_failure_skips_if_idle(
        self, manager: PipelineManager
    ) -> None:
        """Failure handler is a no-op if already IDLE."""
        manager._state = PipelineState.IDLE
        await manager._handle_pipeline_failure("RuntimeError: boom")
        assert manager.state == PipelineState.IDLE

    async def test_handle_pipeline_failure_skips_if_error(
        self, manager: PipelineManager
    ) -> None:
        """Failure handler is a no-op if already in ERROR state."""
        manager._state = PipelineState.ERROR
        manager._error = "previous error"
        await manager._handle_pipeline_failure("new error")
        assert manager.error == "previous error"

    async def test_handle_pipeline_completed_transitions_to_idle(
        self,
        manager: PipelineManager,
        event_bus: EventBus,
    ) -> None:
        """Normal completion transitions RUNNING -> STOPPING -> IDLE."""
        manager._state = PipelineState.RUNNING
        await manager._handle_pipeline_completed()
        assert manager.state == PipelineState.IDLE
        assert manager.detail == "Pipeline finished"

    async def test_handle_pipeline_completed_skips_if_stopping(
        self, manager: PipelineManager
    ) -> None:
        """Completion handler is a no-op if already STOPPING."""
        manager._state = PipelineState.STOPPING
        await manager._handle_pipeline_completed()
        assert manager.state == PipelineState.STOPPING

    async def test_handle_pipeline_failure_publishes_error_event(
        self,
        manager: PipelineManager,
        event_bus: EventBus,
    ) -> None:
        """Pipeline failure publishes PIPELINE_STATE_CHANGED with error."""
        received: list[dict[str, object]] = []

        async def on_event(data: dict[str, object]) -> None:
            received.append(data)

        from tiltometer.events import PIPELINE_STATE_CHANGED

        event_bus.subscribe(PIPELINE_STATE_CHANGED, on_event)
        manager._state = PipelineState.RUNNING
        await manager._handle_pipeline_failure("RuntimeError: boom")
        # Should have received at least one ERROR state event
        error_events = [e for e in received if e["state"] == "error"]
        assert len(error_events) == 1
        assert error_events[0]["error"] == "RuntimeError: boom"

    async def test_handle_pipeline_completed_publishes_idle_event(
        self,
        manager: PipelineManager,
        event_bus: EventBus,
    ) -> None:
        """Normal completion publishes PIPELINE_STATE_CHANGED with idle."""
        received: list[dict[str, object]] = []

        async def on_event(data: dict[str, object]) -> None:
            received.append(data)

        from tiltometer.events import PIPELINE_STATE_CHANGED

        event_bus.subscribe(PIPELINE_STATE_CHANGED, on_event)
        manager._state = PipelineState.RUNNING
        await manager._handle_pipeline_completed()
        idle_events = [e for e in received if e["state"] == "idle"]
        assert len(idle_events) == 1

    def test_done_callback_dispatches_failure(self, manager: PipelineManager) -> None:
        """Done callback schedules _handle_pipeline_failure on exception."""
        task = Mock(spec=asyncio.Task)
        task.cancelled.return_value = False
        task.exception.return_value = RuntimeError("test error")

        with patch("asyncio.ensure_future") as mock_ensure:
            manager._on_pipeline_task_done(task)
            mock_ensure.assert_called_once()

    def test_done_callback_dispatches_completion(
        self, manager: PipelineManager
    ) -> None:
        """Done callback schedules _handle_pipeline_completed on success."""
        task = Mock(spec=asyncio.Task)
        task.cancelled.return_value = False
        task.exception.return_value = None

        with patch("asyncio.ensure_future") as mock_ensure:
            manager._on_pipeline_task_done(task)
            mock_ensure.assert_called_once()


class TestRunPipelineReRaise:
    """Tests for _run_pipeline exception re-raise behavior."""

    async def test_run_pipeline_propagates_exceptions(self) -> None:
        """_run_pipeline re-raises non-CancelledError exceptions."""
        from tiltometer.pipeline_manager import _run_pipeline

        mock_pipeline = AsyncMock()
        mock_pipeline.start = AsyncMock()
        mock_pipeline.stop = AsyncMock()

        async def exploding_run() -> Any:
            raise RuntimeError("audio device lost")
            yield

        mock_pipeline.run = exploding_run
        mock_worker = AsyncMock()

        with pytest.raises(RuntimeError, match="audio device lost"):
            await _run_pipeline(mock_pipeline, mock_worker)

        # pipeline.stop should still be called via finally
        mock_pipeline.stop.assert_awaited_once()

    async def test_run_pipeline_propagates_cancelled_error(self) -> None:
        """_run_pipeline re-raises CancelledError."""
        from tiltometer.pipeline_manager import _run_pipeline

        mock_pipeline = AsyncMock()
        mock_pipeline.start = AsyncMock()
        mock_pipeline.stop = AsyncMock()

        async def cancelled_run() -> Any:
            raise asyncio.CancelledError
            yield

        mock_pipeline.run = cancelled_run
        mock_worker = AsyncMock()

        with pytest.raises(asyncio.CancelledError):
            await _run_pipeline(mock_pipeline, mock_worker)

        mock_pipeline.stop.assert_awaited_once()
