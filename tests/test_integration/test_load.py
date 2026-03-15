"""Load tests: 5 concurrent speakers through the pipeline.

All ML inference is mocked. Tests verify correctness and timing
under concurrent load.
"""

from __future__ import annotations

import asyncio
import logging
import time
import wave
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

from tiltometer.analysis.protocol import EmotionScore, SentimentResult
from tiltometer.config import TiltometerSettings
from tiltometer.events import SENTIMENT_ANALYZED, EventBus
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


def _make_mock_engine() -> MagicMock:
    engine = MagicMock()
    engine.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            text="test speech",
            language="en",
            duration_s=1.0,
            words=None,
            confidence=0.9,
        )
    )
    return engine


def _make_mock_analyzer() -> MagicMock:
    analyzer = MagicMock()
    analyzer.analyze = AsyncMock(
        return_value=SentimentResult(
            text="test speech",
            emotions=[
                EmotionScore(emotion="confidence", score=0.30),
                EmotionScore(emotion="excitement", score=0.70),
                EmotionScore(emotion="encouragement", score=0.10),
                EmotionScore(emotion="relief", score=0.20),
                EmotionScore(emotion="anxiety", score=0.05),
                EmotionScore(emotion="frustration", score=0.02),
                EmotionScore(emotion="anger", score=0.01),
                EmotionScore(emotion="confusion", score=0.01),
            ],
            valence=0.7,
            arousal=0.5,
            primary_emotion="excitement",
            confidence=0.7,
            model_name="test",
        )
    )
    return analyzer


async def _run_speaker(
    wav_path: Path,
    speaker_id: str,
    worker: TranscriptionWorker,
    settings: TiltometerSettings,
) -> None:
    """Run a single speaker through the pipeline with mocked VAD."""
    source = FileAudioSource(wav_path, speaker_id=speaker_id)
    pipeline = AudioPipeline(source, settings)

    with (
        patch.object(pipeline._vad, "_model", create=True),
        patch.object(pipeline._vad, "_get_speech_probability", return_value=0.9),
    ):
        pipeline._vad._initialized = True
        await pipeline.start()
        async for segment, meta in pipeline.run():
            await worker.submit(segment, meta)


class TestConcurrentLoad:
    """Load tests with multiple concurrent speakers."""

    async def test_five_concurrent_speakers(self, tmp_path: Path) -> None:
        """5 speakers feeding one TranscriptionWorker produce events for all 5."""
        event_bus = EventBus()
        settings = TiltometerSettings()
        mock_engine = _make_mock_engine()
        mock_analyzer = _make_mock_analyzer()

        captured: list[dict[str, Any]] = []
        event_bus.subscribe(SENTIMENT_ANALYZED, lambda d: captured.append(d))

        async def on_transcription(result: Any, meta: Any, audio: Any) -> None:
            sentiment = await mock_analyzer.analyze(result.text)
            from tiltometer.pipeline_manager import _build_sentiment_payload

            payload = _build_sentiment_payload(sentiment, meta, "test-session")
            await event_bus.publish(SENTIMENT_ANALYZED, payload)

        worker = TranscriptionWorker(mock_engine, on_result=on_transcription)
        await worker.start()

        speaker_ids = [f"speaker_{i}" for i in range(5)]
        wav_files = []
        for sid in speaker_ids:
            p = tmp_path / f"{sid}.wav"
            _create_wav(p, duration_s=1.0)
            wav_files.append(p)

        tasks = [
            asyncio.create_task(
                _run_speaker(wav_files[i], speaker_ids[i], worker, settings)
            )
            for i in range(5)
        ]
        await asyncio.gather(*tasks)
        await worker.stop()

        found_speakers = {e["speaker_id"] for e in captured}
        for sid in speaker_ids:
            assert sid in found_speakers, f"Missing events for {sid}"

    async def test_load_timing(self, tmp_path: Path) -> None:
        """5 concurrent speakers complete within 10 seconds (mocked ML)."""
        settings = TiltometerSettings()
        mock_engine = _make_mock_engine()
        mock_analyzer = _make_mock_analyzer()
        event_bus = EventBus()

        async def on_transcription(result: Any, meta: Any, audio: Any) -> None:
            sentiment = await mock_analyzer.analyze(result.text)
            from tiltometer.pipeline_manager import _build_sentiment_payload

            payload = _build_sentiment_payload(sentiment, meta, "test-session")
            await event_bus.publish(SENTIMENT_ANALYZED, payload)

        worker = TranscriptionWorker(mock_engine, on_result=on_transcription)
        await worker.start()

        speaker_ids = [f"speaker_{i}" for i in range(5)]
        wav_files = []
        for sid in speaker_ids:
            p = tmp_path / f"{sid}.wav"
            _create_wav(p, duration_s=1.0)
            wav_files.append(p)

        start = time.monotonic()
        tasks = [
            asyncio.create_task(
                _run_speaker(wav_files[i], speaker_ids[i], worker, settings)
            )
            for i in range(5)
        ]
        await asyncio.gather(*tasks)
        await worker.stop()
        elapsed = time.monotonic() - start

        assert elapsed < 10.0, f"Load test took {elapsed:.2f}s, exceeding 10s limit"

    async def test_no_errors_under_load(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Zero ERROR-level log records during concurrent 5-speaker run."""
        settings = TiltometerSettings()
        mock_engine = _make_mock_engine()
        mock_analyzer = _make_mock_analyzer()
        event_bus = EventBus()

        async def on_transcription(result: Any, meta: Any, audio: Any) -> None:
            sentiment = await mock_analyzer.analyze(result.text)
            from tiltometer.pipeline_manager import _build_sentiment_payload

            payload = _build_sentiment_payload(sentiment, meta, "test-session")
            await event_bus.publish(SENTIMENT_ANALYZED, payload)

        worker = TranscriptionWorker(mock_engine, on_result=on_transcription)
        await worker.start()

        speaker_ids = [f"speaker_{i}" for i in range(5)]
        wav_files = []
        for sid in speaker_ids:
            p = tmp_path / f"{sid}.wav"
            _create_wav(p, duration_s=1.0)
            wav_files.append(p)

        with caplog.at_level(logging.DEBUG):
            tasks = [
                asyncio.create_task(
                    _run_speaker(wav_files[i], speaker_ids[i], worker, settings)
                )
                for i in range(5)
            ]
            await asyncio.gather(*tasks)
            await worker.stop()

        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error_records == [], (
            f"Found {len(error_records)} error(s): "
            + "; ".join(r.message for r in error_records)
        )
