"""Entry point for ``python -m tiltometer``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import uvicorn

from tiltometer.analysis.huggingface import HuggingFaceAnalyzer
from tiltometer.api.app import create_app
from tiltometer.api.routes import SessionState
from tiltometer.config import load_settings
from tiltometer.events import (
    AUDIO_ACTIVITY,
    INFLUENCE_UPDATED,
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    SESSION_STOPPED,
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
    from tiltometer.analysis.protocol import SentimentResult
    from tiltometer.config import TiltometerSettings
    from tiltometer.persistence.protocol import SessionRepository
    from tiltometer.sources.base import AudioChunkMeta

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments to parse; defaults to sys.argv if None.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        prog="tiltometer",
        description="Real-time audio sentiment and influence analysis",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config file (default: ./config.yaml)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="WAV file path; overrides audio source to file mode",
    )
    parser.add_argument(
        "--speaker-id",
        type=str,
        default="speaker_0",
        help="Speaker ID for file source (default: speaker_0)",
    )
    return parser.parse_args(argv)


def _create_audio_source(
    settings: TiltometerSettings, args: argparse.Namespace
) -> FileAudioSource | DiscordAudioSource | MicrophoneAudioSource:
    """Select and create the audio source based on settings and CLI args.

    Args:
        settings: Application settings.
        args: Parsed CLI arguments.

    Returns:
        An audio source instance.

    Raises:
        ValueError: If the audio source configuration is invalid.
    """
    if args.file is not None:
        return FileAudioSource(args.file, speaker_id=args.speaker_id)

    if settings.audio_source == "discord":
        return DiscordAudioSource(settings)

    if settings.audio_source == "microphone":
        return MicrophoneAudioSource(
            device=settings.microphone_device,
            speaker_id=args.speaker_id,
        )

    if settings.audio_source == "file":
        msg = (
            "audio_source is 'file' but no --file argument provided. "
            "Use: python -m tiltometer --file path/to/audio.wav"
        )
        raise ValueError(msg)

    msg = f"Unknown audio source: {settings.audio_source!r}"
    raise ValueError(msg)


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


def _subscribe_persistence(event_bus: EventBus, repo: SessionRepository) -> None:
    """Wire persistence callbacks to event bus.

    Args:
        event_bus: The application event bus.
        repo: Session repository for storing events.
    """

    async def _on_sentiment(data: dict[str, Any]) -> None:
        await repo.store_sentiment(
            data["speaker_id"],
            data,
            data["timestamp"],
            session_id=data.get("session_id"),
        )

    async def _on_influence(data: dict[str, Any]) -> None:
        await repo.store_influence(
            data["speaker_id"],
            data,
            data["timestamp"],
            session_id=data.get("session_id"),
        )

    event_bus.subscribe(SENTIMENT_ANALYZED, _on_sentiment)
    event_bus.subscribe(INFLUENCE_UPDATED, _on_influence)


async def _run_pipeline(pipeline: AudioPipeline, worker: TranscriptionWorker) -> None:
    """Background task: read audio pipeline and submit segments for transcription.

    Args:
        pipeline: The audio processing pipeline.
        worker: The transcription worker to submit segments to.
    """
    try:
        await pipeline.start()
        async for segment, meta in pipeline.run():
            await worker.submit(segment, meta)
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Pipeline error")
    finally:
        await pipeline.stop()


async def _async_main(settings: TiltometerSettings, args: argparse.Namespace) -> None:
    """Async application entry point wiring all components.

    Args:
        settings: Application settings.
        args: Parsed CLI arguments.
    """
    # 1. Core
    event_bus = EventBus()
    session_state = SessionState()

    # 2. Audio source
    source = _create_audio_source(settings, args)

    # 3. Processing pipeline
    # NOTE: AudioPipeline.run() calls get_streams() once. For Discord, streams
    # appear dynamically as users join voice. This means the pipeline processes
    # only streams that exist at call time.
    # TODO: Support dynamic stream discovery for Discord voice channels.

    async def on_audio_activity(data: dict[str, Any]) -> None:
        await event_bus.publish(AUDIO_ACTIVITY, data)

    pipeline = AudioPipeline(
        source,  # type: ignore[arg-type]
        settings,
        on_audio_activity=on_audio_activity,
    )

    # 4. ML models
    engine = FasterWhisperEngine(settings)
    analyzer = HuggingFaceAnalyzer(settings)

    # 5. Transcription->Sentiment callback (gated by session state)
    async def on_transcription(result: Any, meta: AudioChunkMeta) -> None:
        if not session_state.is_active:
            return
        sentiment = await analyzer.analyze(result.text)
        await event_bus.publish(
            SENTIMENT_ANALYZED,
            _build_sentiment_payload(sentiment, meta, session_state.session_id or ""),
        )

    worker = TranscriptionWorker(engine, on_result=on_transcription)

    # 6. Downstream consumers
    influence = InfluenceEngine(event_bus, settings)
    repo: SessionRepository
    if settings.persistence_enabled:
        repo = PostgresRepository(settings)
    else:
        repo = NullRepository()

    # 7. Initialize (order matters)
    await engine.initialize()
    await analyzer.initialize()
    await repo.initialize()
    influence.subscribe()
    _subscribe_persistence(event_bus, repo)

    # 8. Session start — persist and publish
    initial_session_id = uuid4().hex
    await repo.create_session(initial_session_id, settings.audio_source, time.time())
    await event_bus.publish(
        SESSION_STARTED,
        {
            "session_id": initial_session_id,
            "timestamp": time.time(),
            "audio_source": settings.audio_source,
        },
    )

    # 9. FastAPI app
    app = create_app(
        settings,
        event_bus,
        repo,
        session_state=session_state,
        influence_engine=influence,
    )

    # 10. Run concurrently
    await worker.start()
    pipeline_task = asyncio.create_task(_run_pipeline(pipeline, worker))

    config = uvicorn.Config(
        app,
        host=settings.server_host,
        port=settings.server_port,
        log_level="debug" if args.debug else "info",
    )
    server = uvicorn.Server(config)
    await server.serve()  # blocks until SIGINT

    # 11. Shutdown (reverse order)
    pipeline_task.cancel()
    async with asyncio.timeout(5):
        await pipeline_task
    await worker.stop()
    await engine.shutdown()
    await analyzer.shutdown()
    influence.unsubscribe()

    # End session — persist and publish (only if still active)
    if session_state.is_active and session_state.session_id:
        await repo.end_session(session_state.session_id, time.time())
        await event_bus.publish(
            SESSION_STOPPED,
            {
                "session_id": session_state.session_id,
                "timestamp": time.time(),
            },
        )
    await repo.shutdown()  # last -- receives SESSION_STOPPED


def main(argv: list[str] | None = None) -> None:
    """Application entry point.

    Args:
        argv: Command-line arguments; defaults to sys.argv if None.
    """
    args = _parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )

    settings = load_settings(config_path=args.config)
    logger.info("Tiltometer starting (source=%s)", settings.audio_source)

    asyncio.run(_async_main(settings, args))


if __name__ == "__main__":
    main()
