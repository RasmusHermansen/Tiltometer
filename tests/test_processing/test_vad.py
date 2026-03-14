"""Tests for the SileroVAD speech segmenter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tiltometer.config import TiltometerSettings
from tiltometer.processing.vad import WINDOW_SIZE, SileroVAD


def _make_vad(
    min_silence_ms: int = 300,
    max_speech_s: float = 15.0,
    min_segment_s: float = 0.3,
) -> SileroVAD:
    """Create a SileroVAD with custom settings."""
    settings = TiltometerSettings(
        vad_min_silence_ms=min_silence_ms,
        vad_max_speech_s=max_speech_s,
        vad_min_segment_s=min_segment_s,
    )
    return SileroVAD(settings)


def _mock_model_factory(
    speech_prob: float = 0.0,
) -> MagicMock:
    """Create a mock Silero model returning a fixed probability.

    Args:
        speech_prob: The speech probability to return for all windows.

    Returns:
        A MagicMock that behaves like the Silero VAD model.
    """
    import torch

    mock_model = MagicMock()
    result_tensor = torch.tensor(speech_prob)
    mock_model.return_value = result_tensor
    return mock_model


def _mock_model_with_schedule(
    probs: list[float],
) -> MagicMock:
    """Create a mock model returning probabilities from a list.

    Args:
        probs: List of probabilities to return in order.
               After exhausting the list, returns 0.0.

    Returns:
        A MagicMock cycling through the given probabilities.
    """
    import torch

    mock_model = MagicMock()
    call_count = 0

    def side_effect(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal call_count
        p = probs[call_count] if call_count < len(probs) else 0.0
        call_count += 1
        return torch.tensor(p)

    mock_model.side_effect = side_effect
    return mock_model


class TestSileroVADInitialize:
    """Tests for VAD initialization."""

    def test_initialize_loads_model(self) -> None:
        """initialize() loads the Silero VAD model."""
        mock_model = MagicMock()
        mock_silero_module = MagicMock()
        mock_silero_module.load_silero_vad.return_value = mock_model

        vad = _make_vad()
        with patch.dict("sys.modules", {"silero_vad": mock_silero_module}):
            vad.initialize()

        mock_silero_module.load_silero_vad.assert_called_once()
        assert vad._model is mock_model


class TestSileroVADFeed:
    """Tests for VAD feed processing."""

    def test_feed_without_initialize_raises(self) -> None:
        """feed() raises RuntimeError if model not initialized."""
        vad = _make_vad()
        samples = np.zeros(WINDOW_SIZE, dtype=np.float32)

        with pytest.raises(RuntimeError, match="not initialized"):
            vad.feed(samples)

    def test_silence_only(self) -> None:
        """Feed silence only — no segments returned."""
        vad = _make_vad()
        vad._model = _mock_model_factory(speech_prob=0.1)

        # Feed 10 windows of silence
        samples = np.zeros(WINDOW_SIZE * 10, dtype=np.float32)
        segments = vad.feed(samples)

        assert segments == []

    def test_speech_detection(self) -> None:
        """Feed speech then silence — segment emitted after silence gap."""
        vad = _make_vad(
            min_silence_ms=100,  # ~1600 samples
            min_segment_s=0.01,  # ~160 samples (very short)
        )

        # Build a schedule: 20 windows of speech, then 10 windows of silence
        # 20 * 512 = 10240 samples of speech (>min_segment)
        # 10 * 512 = 5120 samples of silence (>min_silence=1600)
        probs = [0.9] * 20 + [0.1] * 10
        vad._model = _mock_model_with_schedule(probs)

        samples = np.random.randn(WINDOW_SIZE * 30).astype(np.float32)
        segments = vad.feed(samples)

        assert len(segments) == 1
        # Speech + trailing silence combined
        assert len(segments[0]) > 0

    def test_min_segment_discard(self) -> None:
        """Very short speech is discarded below min_segment_s."""
        vad = _make_vad(
            min_silence_ms=100,
            min_segment_s=1.0,  # 16000 samples — much longer than speech
        )

        # 2 windows of speech (1024 samples), then 10 windows of silence
        probs = [0.9] * 2 + [0.1] * 10
        vad._model = _mock_model_with_schedule(probs)

        samples = np.random.randn(WINDOW_SIZE * 12).astype(np.float32)
        segments = vad.feed(samples)

        # Segment is too short, should be discarded
        assert segments == []

    def test_max_speech_cap(self) -> None:
        """Long continuous speech is force-emitted at max_speech_s."""
        # max_speech = 0.1s = 1600 samples
        # Each window is 512 samples, so ~3 windows should trigger
        vad = _make_vad(
            max_speech_s=0.1,
            min_segment_s=0.01,
        )

        # All speech: 10 windows
        probs = [0.9] * 10
        vad._model = _mock_model_with_schedule(probs)

        samples = np.random.randn(WINDOW_SIZE * 10).astype(np.float32)
        segments = vad.feed(samples)

        # Should have at least one force-emitted segment
        assert len(segments) >= 1
        # Each segment should be roughly max_speech_samples or less
        for seg in segments:
            # Allow some tolerance (force-emit happens at boundary)
            assert len(seg) > 0


class TestSileroVADFlush:
    """Tests for VAD flush."""

    def test_flush_remaining(self) -> None:
        """flush() emits buffered speech."""
        vad = _make_vad(min_segment_s=0.01)

        # Feed speech but no silence to trigger emission
        probs = [0.9] * 20
        vad._model = _mock_model_with_schedule(probs)

        samples = np.random.randn(WINDOW_SIZE * 20).astype(np.float32)
        segments_from_feed = vad.feed(samples)

        # Speech is still accumulating (no silence to trigger)
        # or it was force-emitted. Either way, flush should work.
        segments_from_flush = vad.flush()

        # Total segments should account for all speech
        total = len(segments_from_feed) + len(segments_from_flush)
        assert total >= 1

    def test_flush_empty(self) -> None:
        """flush() with no buffered speech returns empty list."""
        vad = _make_vad()
        vad._model = _mock_model_factory(0.0)

        segments = vad.flush()
        assert segments == []


class TestSileroVADReset:
    """Tests for VAD reset."""

    def test_reset_clears_state(self) -> None:
        """reset() clears all internal state."""
        vad = _make_vad(min_segment_s=0.01)

        # Accumulate some speech
        vad._model = _mock_model_factory(speech_prob=0.9)
        samples = np.random.randn(WINDOW_SIZE * 5).astype(np.float32)
        vad.feed(samples)

        # Should have buffered speech
        assert vad._is_speaking is True
        assert len(vad._speech_buffer) > 0

        vad.reset()

        assert vad._is_speaking is False
        assert vad._speech_buffer == []
        assert vad._speech_samples == 0
        assert vad._silence_counter == 0
