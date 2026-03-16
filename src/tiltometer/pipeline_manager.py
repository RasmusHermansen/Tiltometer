"""Pipeline lifecycle manager — state machine for start/stop control."""

from __future__ import annotations

import asyncio
import enum
import logging
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tiltometer.analysis.fused_analyzer import FusedAnalyzer
from tiltometer.analysis.huggingface import HuggingFaceAnalyzer
from tiltometer.analysis.ser_wav2vec2 import Wav2Vec2EmotionAnalyzer
from tiltometer.events import (
    AUDIO_ACTIVITY,
    PIPELINE_STATE_CHANGED,
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    EventBus,
)
from tiltometer.influence.engine import InfluenceEngine
from tiltometer.persistence.null import NullRepository
from tiltometer.persistence.postgres import PostgresRepository
from tiltometer.processing.pipeline import AudioPipeline
from tiltometer.sources.discord import DiscordAudioSource
from tiltometer.sources.file import FileAudioSource
from tiltometer.sources.microphone import MicrophoneAudioSource
from tiltometer.transcription.faster_whisper import FasterWhisperEngine
from tiltometer.transcription.worker import TranscriptionWorker

if TYPE_CHECKING:
    import numpy as np

    from tiltometer.analysis.protocol import SentimentResult
    from tiltometer.api.routes import SessionState
    from tiltometer.config import TiltometerSettings
    from tiltometer.persistence.protocol import SessionRepository
    from tiltometer.sources.base import AudioChunkMeta
    from tiltometer.transcription.protocol import TranscriptionResult

logger = logging.getLogger(__name__)

_MODEL_INIT_TIMEOUT_S = 120  # seconds — detect stuck GPU or download

_CONFIG_FIELDS: set[str] = {
    "audio_source",
    "microphone_device",
    "whisper_model_size",
    "whisper_device",
    "whisper_compute_type",
    "whisper_language",
    "whisper_beam_size",
    "whisper_initial_prompt",
    "whisper_condition_on_previous_text",
    "whisper_word_timestamps",
    "whisper_repetition_penalty",
    "sentiment_model_name",
    "sentiment_device",
    "ser_enabled",
    "ser_model_name",
    "ser_device",
    "ser_fusion_alpha",
}


class PipelineState(enum.Enum):
    """Pipeline lifecycle states."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class PipelineManager:
    """Manages the full pipeline lifecycle as a state machine.

    States: IDLE -> STARTING -> RUNNING -> STOPPING -> IDLE
                  -> ERROR (on failure)
    """

    def __init__(
        self,
        event_bus: EventBus,
        settings: TiltometerSettings,
        session_state: SessionState,
    ) -> None:
        self._event_bus = event_bus
        self._settings = settings
        self._session_state = session_state
        self._state = PipelineState.IDLE
        self._error: str | None = None
        self._detail: str | None = None
        self._lock = asyncio.Lock()

        # Component references (populated during start)
        self._pipeline: AudioPipeline | None = None
        self._engine: FasterWhisperEngine | None = None
        self._analyzer: HuggingFaceAnalyzer | None = None
        self._ser_analyzer: Wav2Vec2EmotionAnalyzer | None = None
        self._fused_analyzer: FusedAnalyzer | None = None
        self._worker: TranscriptionWorker | None = None
        self._influence: InfluenceEngine | None = None
        self._repo: SessionRepository | None = None
        self._persistence_sub: PersistenceSubscription | None = None
        self._pipeline_task: asyncio.Task[None] | None = None
        self._handler_task: asyncio.Task[None] | None = None

        # CLI overrides
        self._file_path: str | None = None
        self._speaker_id: str = "speaker_0"

    @property
    def state(self) -> PipelineState:
        """Current pipeline state."""
        return self._state

    @property
    def error(self) -> str | None:
        """Error message if in ERROR state."""
        return self._error

    @property
    def detail(self) -> str | None:
        """Detail/progress message."""
        return self._detail

    @property
    def influence_engine(self) -> InfluenceEngine | None:
        """Current influence engine, if pipeline is running."""
        return self._influence

    @property
    def repo(self) -> SessionRepository | None:
        """Current session repository, if pipeline is running."""
        return self._repo

    def set_file_override(self, file_path: str, speaker_id: str = "speaker_0") -> None:
        """Set file source override (from CLI --file flag).

        Args:
            file_path: Path to WAV file.
            speaker_id: Speaker ID for file source.
        """
        self._file_path = file_path
        self._speaker_id = speaker_id

    async def _set_state(
        self,
        new_state: PipelineState,
        error: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Update state and publish change event.

        Args:
            new_state: The new pipeline state.
            error: Error message (for ERROR state).
            detail: Progress detail message.
        """
        self._state = new_state
        self._error = error
        self._detail = detail
        await self._event_bus.publish(
            PIPELINE_STATE_CHANGED,
            {
                "state": new_state.value,
                "error": error,
                "detail": detail,
            },
        )

    def _create_audio_source(
        self,
    ) -> FileAudioSource | DiscordAudioSource | MicrophoneAudioSource:
        """Create audio source from current settings.

        Returns:
            An audio source instance.

        Raises:
            ValueError: If the audio source configuration is invalid.
        """
        settings = self._settings

        if self._file_path is not None:
            from pathlib import Path

            return FileAudioSource(Path(self._file_path), speaker_id=self._speaker_id)

        if settings.audio_source == "discord":
            return DiscordAudioSource(settings)

        if settings.audio_source == "microphone":
            return MicrophoneAudioSource(
                device=settings.microphone_device,
                speaker_id=self._speaker_id,
            )

        if settings.audio_source == "file":
            msg = (
                "audio_source is 'file' but no --file argument provided. "
                "Use: python -m tiltometer --file path/to/audio.wav"
            )
            raise ValueError(msg)

        msg = f"Unknown audio source: {settings.audio_source!r}"
        raise ValueError(msg)

    async def start(self) -> None:
        """Start the pipeline. Only valid when IDLE.

        Raises:
            RuntimeError: If not in IDLE state.
        """
        async with self._lock:
            if self._state not in (PipelineState.IDLE, PipelineState.ERROR):
                msg = f"Cannot start pipeline in state {self._state.value}"
                raise RuntimeError(msg)

            try:
                await self._set_state(
                    PipelineState.STARTING, detail="Creating audio source..."
                )

                # 1. Audio source
                source = self._create_audio_source()

                # 2. Processing pipeline
                async def on_audio_activity(data: dict[str, Any]) -> None:
                    await self._event_bus.publish(AUDIO_ACTIVITY, data)

                await self._set_state(
                    PipelineState.STARTING, detail="Creating audio pipeline..."
                )
                pipeline = AudioPipeline(
                    source,  # type: ignore[arg-type]
                    self._settings,
                    on_audio_activity=on_audio_activity,
                )

                # 3. ML models (with timeout to detect stuck GPU/downloads)
                await self._set_state(
                    PipelineState.STARTING, detail="Loading Whisper model..."
                )
                engine = FasterWhisperEngine(self._settings)
                async with asyncio.timeout(_MODEL_INIT_TIMEOUT_S):
                    await engine.initialize()

                await self._set_state(
                    PipelineState.STARTING, detail="Loading sentiment model..."
                )
                analyzer = HuggingFaceAnalyzer(self._settings)
                async with asyncio.timeout(_MODEL_INIT_TIMEOUT_S):
                    await analyzer.initialize()

                # 3b. Optional SER model + fusion
                ser_analyzer: Wav2Vec2EmotionAnalyzer | None = None
                fused: FusedAnalyzer | None = None
                if self._settings.ser_enabled:
                    await self._set_state(
                        PipelineState.STARTING, detail="Loading SER model..."
                    )
                    ser_analyzer = Wav2Vec2EmotionAnalyzer(self._settings)
                    async with asyncio.timeout(_MODEL_INIT_TIMEOUT_S):
                        await ser_analyzer.initialize()
                    fused = FusedAnalyzer(
                        analyzer, ser_analyzer, alpha=self._settings.ser_fusion_alpha
                    )

                # 4. Transcription worker with session-gated callback
                session_state = self._session_state

                async def on_transcription(
                    result: TranscriptionResult,
                    meta: AudioChunkMeta,
                    audio: np.ndarray,
                ) -> None:
                    if not session_state.is_active:
                        return
                    if fused is not None:
                        sentiment = await fused.analyze(result.text, audio)
                    else:
                        sentiment = await analyzer.analyze(result.text)
                    payload = _build_sentiment_payload(
                        sentiment, meta, session_state.session_id or ""
                    )
                    await self._event_bus.publish(SENTIMENT_ANALYZED, payload)

                worker = TranscriptionWorker(engine, on_result=on_transcription)

                # 5. Downstream consumers
                await self._set_state(
                    PipelineState.STARTING, detail="Initializing downstream..."
                )
                influence = InfluenceEngine(self._event_bus, self._settings)
                repo: SessionRepository
                if self._settings.persistence_enabled:
                    repo = PostgresRepository(self._settings)
                else:
                    repo = NullRepository()

                await repo.initialize()
                influence.subscribe()
                persistence_sub = PersistenceSubscription(self._event_bus, repo)
                persistence_sub.subscribe()

                # 6. Session start
                initial_session_id = uuid4().hex
                await repo.create_session(
                    initial_session_id, self._settings.audio_source, time.time()
                )
                await self._event_bus.publish(
                    SESSION_STARTED,
                    {
                        "session_id": initial_session_id,
                        "timestamp": time.time(),
                        "audio_source": self._settings.audio_source,
                    },
                )

                # 7. Start pipeline task
                await worker.start()
                pipeline_task = asyncio.create_task(_run_pipeline(pipeline, worker))
                pipeline_task.add_done_callback(self._on_pipeline_task_done)

                # Store references
                self._pipeline = pipeline
                self._engine = engine
                self._analyzer = analyzer
                self._ser_analyzer = ser_analyzer
                self._fused_analyzer = fused
                self._worker = worker
                self._influence = influence
                self._persistence_sub = persistence_sub
                self._repo = repo
                self._pipeline_task = pipeline_task

                await self._set_state(PipelineState.RUNNING, detail="Pipeline running")

            except Exception as exc:
                logger.exception("Pipeline start failed")
                await self._set_state(
                    PipelineState.ERROR, error=str(exc), detail="Start failed"
                )
                # Clean up any partially initialized components
                await self._cleanup_components()
                raise

    async def stop(self) -> None:
        """Stop the pipeline. Only valid when RUNNING.

        Raises:
            RuntimeError: If not in RUNNING state.
        """
        async with self._lock:
            if self._state != PipelineState.RUNNING:
                msg = f"Cannot stop pipeline in state {self._state.value}"
                raise RuntimeError(msg)

            await self._set_state(PipelineState.STOPPING, detail="Stopping pipeline...")
            try:
                await self._shutdown_components()
                await self._set_state(PipelineState.IDLE, detail="Pipeline stopped")
            except Exception as exc:
                logger.exception("Pipeline stop failed")
                await self._set_state(
                    PipelineState.ERROR, error=str(exc), detail="Stop failed"
                )
                raise

    async def _shutdown_components(self) -> None:
        """Shut down all components in reverse order."""
        from tiltometer.events import SESSION_STOPPED

        # Cancel pipeline task
        if self._pipeline_task is not None:
            self._pipeline_task.cancel()
            try:
                async with asyncio.timeout(5):
                    await self._pipeline_task
            except (asyncio.CancelledError, TimeoutError):
                pass
            self._pipeline_task = None

        # Stop worker
        if self._worker is not None:
            await self._worker.stop()

        # Shutdown ML models
        if self._engine is not None:
            await self._engine.shutdown()
        if self._analyzer is not None:
            await self._analyzer.shutdown()
        if self._ser_analyzer is not None:
            await self._ser_analyzer.shutdown()

        # Unsubscribe event handlers
        if self._persistence_sub is not None:
            self._persistence_sub.unsubscribe()
        if self._influence is not None:
            self._influence.unsubscribe()

        # End session
        if (
            self._session_state.is_active
            and self._session_state.session_id
            and self._repo is not None
        ):
            await self._repo.end_session(self._session_state.session_id, time.time())
            await self._event_bus.publish(
                SESSION_STOPPED,
                {
                    "session_id": self._session_state.session_id,
                    "timestamp": time.time(),
                },
            )

        # Shutdown repo
        if self._repo is not None:
            await self._repo.shutdown()

        self._cleanup_refs()

    async def _cleanup_components(self) -> None:
        """Best-effort cleanup of partially initialized components."""
        try:
            if self._worker is not None:
                await self._worker.stop()
        except Exception:
            pass
        try:
            if self._engine is not None:
                await self._engine.shutdown()
        except Exception:
            pass
        try:
            if self._analyzer is not None:
                await self._analyzer.shutdown()
        except Exception:
            pass
        try:
            if self._ser_analyzer is not None:
                await self._ser_analyzer.shutdown()
        except Exception:
            pass
        try:
            if self._persistence_sub is not None:
                self._persistence_sub.unsubscribe()
        except Exception:
            pass
        try:
            if self._influence is not None:
                self._influence.unsubscribe()
        except Exception:
            pass
        try:
            if self._repo is not None:
                await self._repo.shutdown()
        except Exception:
            pass
        self._cleanup_refs()

    def _cleanup_refs(self) -> None:
        """Null out all component references."""
        self._pipeline = None
        self._engine = None
        self._analyzer = None
        self._ser_analyzer = None
        self._fused_analyzer = None
        self._worker = None
        self._influence = None
        self._persistence_sub = None
        self._repo = None
        self._pipeline_task = None

    def _on_pipeline_task_done(self, task: asyncio.Task[None]) -> None:
        """Synchronous done-callback for the pipeline task.

        Dispatches to async handlers via ensure_future. Runs in the
        event loop thread so ensure_future is safe.

        Args:
            task: The completed pipeline task.
        """
        if task.cancelled():
            return

        # Cancel any prior handler to avoid orphaned tasks
        if self._handler_task is not None and not self._handler_task.done():
            self._handler_task.cancel()

        exc = task.exception()
        if exc is not None:
            self._handler_task = asyncio.ensure_future(
                self._handle_pipeline_failure(f"{type(exc).__name__}: {exc}")
            )
        else:
            self._handler_task = asyncio.ensure_future(
                self._handle_pipeline_completed()
            )

    async def _handle_pipeline_failure(self, error_msg: str) -> None:
        """Handle unexpected pipeline task failure.

        Transitions to ERROR state and cleans up components.

        Args:
            error_msg: Description of the error.
        """
        async with self._lock:
            if self._state in (
                PipelineState.STOPPING,
                PipelineState.IDLE,
                PipelineState.ERROR,
            ):
                return
            logger.error("Pipeline task failed: %s", error_msg)
            await self._set_state(
                PipelineState.ERROR, error=error_msg, detail="Pipeline crashed"
            )
            # Task already exited; null it to prevent _shutdown_components
            # from trying to cancel/await it again.
            self._pipeline_task = None
            await self._cleanup_components()

    async def _handle_pipeline_completed(self) -> None:
        """Handle normal pipeline task completion (e.g. file source exhausted).

        Transitions to IDLE via shutdown.
        """
        async with self._lock:
            if self._state in (
                PipelineState.STOPPING,
                PipelineState.IDLE,
                PipelineState.ERROR,
            ):
                return
            logger.info("Pipeline task completed normally")
            await self._set_state(
                PipelineState.STOPPING, detail="Pipeline finished, shutting down..."
            )
            # Task already exited; null it before shutdown.
            self._pipeline_task = None
            try:
                await self._shutdown_components()
                await self._set_state(PipelineState.IDLE, detail="Pipeline finished")
            except Exception as exc:
                logger.exception("Cleanup after pipeline completion failed")
                await self._set_state(
                    PipelineState.ERROR,
                    error=str(exc),
                    detail="Cleanup failed",
                )

    def update_settings(self, updates: dict[str, Any]) -> None:
        """Update settings while pipeline is idle.

        Args:
            updates: Dictionary of setting field names to new values.

        Raises:
            RuntimeError: If pipeline is not IDLE.
        """
        if self._state not in (PipelineState.IDLE, PipelineState.ERROR):
            msg = f"Cannot update settings in state {self._state.value}"
            raise RuntimeError(msg)

        for key, value in updates.items():
            if hasattr(self._settings, key):
                object.__setattr__(self._settings, key, value)

    def get_config(self) -> dict[str, Any]:
        """Return current settings as a dictionary.

        Returns:
            Dictionary of current settings values.
        """
        return self._settings.model_dump(include=_CONFIG_FIELDS)


def _build_sentiment_payload(
    sentiment: SentimentResult, meta: AudioChunkMeta, session_id: str
) -> dict[str, Any]:
    """Build event payload from sentiment result and audio metadata.

    Args:
        sentiment: The analyzed sentiment result.
        meta: Audio chunk metadata with speaker information.
        session_id: Current session identifier.

    Returns:
        Dictionary payload for the SENTIMENT_ANALYZED event.
    """
    return {
        "speaker_id": meta.speaker_id or "unknown",
        "text": sentiment.text,
        "emotions": [
            {"emotion": e.emotion, "score": e.score} for e in sentiment.emotions
        ],
        "valence": sentiment.valence,
        "arousal": sentiment.arousal,
        "primary_emotion": sentiment.primary_emotion,
        "confidence": sentiment.confidence,
        "model_name": sentiment.model_name,
        "timestamp": time.time(),
        "session_id": session_id,
    }


class PersistenceSubscription:
    """Manages persistence event bus subscriptions.

    Provides clean subscribe/unsubscribe lifecycle for persistence
    callbacks, making them testable and properly cleanable.
    """

    def __init__(self, event_bus: EventBus, repo: SessionRepository) -> None:
        self._event_bus = event_bus
        self._repo = repo

    def subscribe(self) -> None:
        """Subscribe persistence callbacks to the event bus."""
        from tiltometer.events import INFLUENCE_UPDATED

        self._event_bus.subscribe(SENTIMENT_ANALYZED, self._on_sentiment)
        self._event_bus.subscribe(INFLUENCE_UPDATED, self._on_influence)

    def unsubscribe(self) -> None:
        """Unsubscribe persistence callbacks from the event bus."""
        from tiltometer.events import INFLUENCE_UPDATED

        self._event_bus.unsubscribe(SENTIMENT_ANALYZED, self._on_sentiment)
        self._event_bus.unsubscribe(INFLUENCE_UPDATED, self._on_influence)

    async def _on_sentiment(self, data: dict[str, Any]) -> None:
        """Handle sentiment.analyzed events."""
        await self._repo.store_sentiment(
            data["speaker_id"],
            data,
            data["timestamp"],
            session_id=data.get("session_id"),
        )

    async def _on_influence(self, data: dict[str, Any]) -> None:
        """Handle influence.updated events."""
        await self._repo.store_influence(
            data["speaker_id"],
            data,
            data["timestamp"],
            session_id=data.get("session_id"),
        )


async def _run_pipeline(pipeline: AudioPipeline, worker: TranscriptionWorker) -> None:
    """Background task: read audio pipeline and submit segments.

    Args:
        pipeline: The audio processing pipeline.
        worker: The transcription worker to submit segments to.
    """
    try:
        await pipeline.start()
        async for segment, meta in pipeline.run():
            await worker.submit(segment, meta)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Pipeline error")
        raise
    finally:
        await pipeline.stop()
