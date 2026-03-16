"""End-to-end integration tests for the Tiltometer pipeline.

Uses real EventBus, AudioPipeline, normalizer, VAD state machine,
TranscriptionWorker, and InfluenceEngine. ML inference (Whisper, GoEmotions,
Silero VAD) is mocked to avoid requiring GPU/models in CI.
"""

from __future__ import annotations

import wave
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

from tiltometer.analysis.protocol import EmotionScore, SentimentResult
from tiltometer.config import TiltometerSettings
from tiltometer.events import (
    INFLUENCE_UPDATED,
    SENTIMENT_ANALYZED,
    SESSION_STARTED,
    SESSION_STOPPED,
    EventBus,
)
from tiltometer.influence.engine import InfluenceEngine
from tiltometer.persistence.null import NullRepository
from tiltometer.pipeline_manager import PersistenceSubscription
from tiltometer.processing.pipeline import AudioPipeline
from tiltometer.sources.file import FileAudioSource
from tiltometer.transcription.protocol import TranscriptionResult
from tiltometer.transcription.worker import TranscriptionWorker


def _create_wav(path: Path, duration_s: float = 1.0) -> None:
    """Create a mono 16kHz WAV file with a 440Hz sine wave."""
    sample_rate = 16000
    n_samples = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n_samples, dtype=np.float32)
    data = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    int16_data = (data * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())


@pytest.fixture
def wav_file(tmp_path: Path) -> Path:
    """Generate a 1-second 16kHz mono WAV with 440Hz sine."""
    p = tmp_path / "test.wav"
    _create_wav(p, duration_s=1.0)
    return p


def _make_transcription_result() -> TranscriptionResult:
    return TranscriptionResult(
        text="I am very happy about this",
        language="en",
        duration_s=1.0,
        words=None,
        confidence=0.95,
    )


def _make_sentiment_result() -> SentimentResult:
    return SentimentResult(
        text="I am very happy about this",
        emotions=[
            EmotionScore(emotion="confidence", score=0.40),
            EmotionScore(emotion="excitement", score=0.85),
            EmotionScore(emotion="encouragement", score=0.10),
            EmotionScore(emotion="relief", score=0.30),
            EmotionScore(emotion="anxiety", score=0.02),
            EmotionScore(emotion="frustration", score=0.01),
            EmotionScore(emotion="anger", score=0.01),
            EmotionScore(emotion="confusion", score=0.01),
        ],
        valence=0.8,
        arousal=0.6,
        primary_emotion="excitement",
        confidence=0.85,
        model_name="SamLowe/roberta-base-go_emotions",
    )


@pytest.fixture
def mock_engine() -> MagicMock:
    """Mock TranscriptionEngine returning a known result."""
    engine = MagicMock()
    engine.transcribe = AsyncMock(return_value=_make_transcription_result())
    return engine


@pytest.fixture
def mock_analyzer() -> MagicMock:
    """Mock SentimentAnalyzer returning a known result."""
    analyzer = MagicMock()
    analyzer.analyze = AsyncMock(return_value=_make_sentiment_result())
    return analyzer


async def _run_pipeline_with_vad_mock(
    pipeline: AudioPipeline,
    worker: TranscriptionWorker,
    timeout_s: float = 5.0,
) -> None:
    """Run the pipeline with VAD neural network mocked out.

    Patches the Silero model to always return high speech probability,
    keeping the real VAD state machine logic (buffer accumulation,
    silence detection, min segment filtering).
    """
    with (
        patch.object(pipeline._vad, "_model", create=True),
        patch.object(pipeline._vad, "_get_speech_probability", return_value=0.9),
    ):
        pipeline._vad._initialized = True
        await pipeline.start()
        # Override source connect since start() calls it, and we need
        # the VAD mock active during run()
        async for segment, meta in pipeline.run():
            await worker.submit(segment, meta)


class TestFullPipelineE2E:
    """End-to-end pipeline integration tests."""

    async def test_full_pipeline_sentiment_event(
        self,
        wav_file: Path,
        mock_engine: MagicMock,
        mock_analyzer: MagicMock,
    ) -> None:
        """FileAudioSource through full pipeline emits SENTIMENT_ANALYZED."""
        event_bus = EventBus()
        settings = TiltometerSettings()
        source = FileAudioSource(wav_file, speaker_id="alice")

        captured: list[dict[str, Any]] = []
        event_bus.subscribe(SENTIMENT_ANALYZED, lambda d: captured.append(d))

        async def on_transcription(result: Any, meta: Any, audio: Any) -> None:
            sentiment = await mock_analyzer.analyze(result.text)
            from tiltometer.pipeline_manager import _build_sentiment_payload

            payload = _build_sentiment_payload(sentiment, meta, "test-session")
            await event_bus.publish(SENTIMENT_ANALYZED, payload)

        worker = TranscriptionWorker(mock_engine, on_result=on_transcription)
        pipeline = AudioPipeline(source, settings)

        await worker.start()
        await _run_pipeline_with_vad_mock(pipeline, worker)
        await worker.stop()

        assert len(captured) > 0
        event = captured[0]
        assert event["speaker_id"] == "alice"
        assert event["text"] == "I am very happy about this"
        assert event["primary_emotion"] == "excitement"
        assert event["valence"] == 0.8
        assert len(event["emotions"]) == 8

    async def test_full_pipeline_influence_event(
        self,
        wav_file: Path,
        mock_engine: MagicMock,
        mock_analyzer: MagicMock,
    ) -> None:
        """Full pipeline with InfluenceEngine produces INFLUENCE_UPDATED events."""
        event_bus = EventBus()
        settings = TiltometerSettings()
        source = FileAudioSource(wav_file, speaker_id="alice")

        influence_events: list[dict[str, Any]] = []
        event_bus.subscribe(INFLUENCE_UPDATED, lambda d: influence_events.append(d))

        influence = InfluenceEngine(event_bus, settings)
        influence.subscribe()

        async def on_transcription(result: Any, meta: Any, audio: Any) -> None:
            sentiment = await mock_analyzer.analyze(result.text)
            from tiltometer.pipeline_manager import _build_sentiment_payload

            payload = _build_sentiment_payload(sentiment, meta, "test-session")
            await event_bus.publish(SENTIMENT_ANALYZED, payload)

        worker = TranscriptionWorker(mock_engine, on_result=on_transcription)
        pipeline = AudioPipeline(source, settings)

        await worker.start()
        await _run_pipeline_with_vad_mock(pipeline, worker)
        await worker.stop()

        influence.unsubscribe()

        assert len(influence_events) > 0
        event = influence_events[0]
        assert "speaker_id" in event

    async def test_multiple_speakers(
        self,
        tmp_path: Path,
        mock_engine: MagicMock,
        mock_analyzer: MagicMock,
    ) -> None:
        """Two speakers produce events with distinct speaker_ids."""
        wav1 = tmp_path / "speaker1.wav"
        wav2 = tmp_path / "speaker2.wav"
        _create_wav(wav1, duration_s=1.0)
        _create_wav(wav2, duration_s=1.0)

        event_bus = EventBus()
        settings = TiltometerSettings()

        captured: list[dict[str, Any]] = []
        event_bus.subscribe(SENTIMENT_ANALYZED, lambda d: captured.append(d))

        async def on_transcription(result: Any, meta: Any, audio: Any) -> None:
            sentiment = await mock_analyzer.analyze(result.text)
            from tiltometer.pipeline_manager import _build_sentiment_payload

            payload = _build_sentiment_payload(sentiment, meta, "test-session")
            await event_bus.publish(SENTIMENT_ANALYZED, payload)

        worker = TranscriptionWorker(mock_engine, on_result=on_transcription)
        await worker.start()

        for wav_path, speaker_id in [(wav1, "speaker_a"), (wav2, "speaker_b")]:
            source = FileAudioSource(wav_path, speaker_id=speaker_id)
            pipeline = AudioPipeline(source, settings)
            await _run_pipeline_with_vad_mock(pipeline, worker)

        await worker.stop()

        speaker_ids = {e["speaker_id"] for e in captured}
        assert "speaker_a" in speaker_ids
        assert "speaker_b" in speaker_ids

    async def test_session_lifecycle_events(self) -> None:
        """SESSION_STARTED and SESSION_STOPPED events are captured by subscribers."""
        event_bus = EventBus()

        started: list[dict[str, Any]] = []
        stopped: list[dict[str, Any]] = []
        event_bus.subscribe(SESSION_STARTED, lambda d: started.append(d))
        event_bus.subscribe(SESSION_STOPPED, lambda d: stopped.append(d))

        await event_bus.publish(
            SESSION_STARTED,
            {"session_id": "test-123", "timestamp": 1.0, "audio_source": "file"},
        )
        await event_bus.publish(
            SESSION_STOPPED,
            {"session_id": "test-123", "timestamp": 2.0},
        )

        assert len(started) == 1
        assert started[0]["session_id"] == "test-123"
        assert len(stopped) == 1
        assert stopped[0]["session_id"] == "test-123"

    async def test_persistence_receives_events(self) -> None:
        """PersistenceSubscription wires repo to receive events."""
        event_bus = EventBus()
        repo = NullRepository()
        await repo.initialize()

        # Spy on the repo methods
        repo.store_sentiment = AsyncMock()  # type: ignore[method-assign]
        repo.store_influence = AsyncMock()  # type: ignore[method-assign]

        sub = PersistenceSubscription(event_bus, repo)
        sub.subscribe()

        sentiment_data = {
            "speaker_id": "alice",
            "text": "hello",
            "emotions": [],
            "valence": 0.5,
            "arousal": 0.5,
            "primary_emotion": "neutral",
            "confidence": 0.9,
            "model_name": "test",
            "timestamp": 100.0,
        }
        await event_bus.publish(SENTIMENT_ANALYZED, sentiment_data)

        repo.store_sentiment.assert_called_once_with(
            "alice", sentiment_data, 100.0, session_id=None
        )

        influence_data = {
            "speaker_id": "alice",
            "timestamp": 101.0,
            "scores": {},
        }
        await event_bus.publish(INFLUENCE_UPDATED, influence_data)

        repo.store_influence.assert_called_once_with(
            "alice", influence_data, 101.0, session_id=None
        )
        await repo.shutdown()
