"""Tests for the audio normalizer functions."""

from __future__ import annotations

import numpy as np

from tiltometer.processing.normalizer import (
    _ensure_float32,
    _resample,
    _stereo_to_mono,
    normalize_chunk,
)
from tiltometer.sources.base import AudioChunk


class TestNormalizeChunk:
    """Tests for the normalize_chunk function."""

    def test_passthrough_16k_mono_float32(self) -> None:
        """Already-normalized audio passes through without changes."""
        data = np.random.randn(1600).astype(np.float32)
        chunk = AudioChunk(data=data, timestamp=1.0, sample_rate=16000)

        result = normalize_chunk(chunk)

        assert result.sample_rate == 16000
        assert result.timestamp == 1.0
        np.testing.assert_array_equal(result.data, data)

    def test_stereo_to_mono(self) -> None:
        """Stereo audio is averaged to mono."""
        left = np.ones(800, dtype=np.float32)
        right = np.full(800, 0.5, dtype=np.float32)
        stereo = np.column_stack([left, right])

        chunk = AudioChunk(data=stereo, timestamp=0.0, sample_rate=16000)
        result = normalize_chunk(chunk)

        assert result.data.ndim == 1
        assert len(result.data) == 800
        # Average of 1.0 and 0.5 = 0.75
        np.testing.assert_allclose(result.data, 0.75, atol=1e-6)

    def test_resample_48k_to_16k(self) -> None:
        """48kHz audio is resampled to 16kHz."""
        # 48kHz sine wave, 0.1 seconds = 4800 samples
        t = np.linspace(0, 0.1, 4800, dtype=np.float32)
        data = np.sin(2 * np.pi * 440 * t).astype(np.float32)

        chunk = AudioChunk(data=data, timestamp=0.0, sample_rate=48000)
        result = normalize_chunk(chunk)

        assert result.sample_rate == 16000
        # 4800 samples at 48kHz = 1600 samples at 16kHz
        assert len(result.data) == 1600
        assert result.data.dtype == np.float32

    def test_int16_to_float32(self) -> None:
        """int16 audio is converted to float32 in [-1, 1]."""
        int16_data = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
        chunk = AudioChunk(data=int16_data, timestamp=0.0, sample_rate=16000)
        result = normalize_chunk(chunk)

        assert result.data.dtype == np.float32
        np.testing.assert_allclose(
            result.data,
            [0.0, 0.5, -0.5, 32767 / 32768, -1.0],
            atol=1e-4,
        )

    def test_combined_stereo_48k_int16(self) -> None:
        """All transformations applied: stereo 48kHz int16 -> mono 16kHz float32."""
        n_samples = 4800  # 0.1s at 48kHz
        left = np.full(n_samples, 16384, dtype=np.int16)
        right = np.full(n_samples, -16384, dtype=np.int16)
        stereo = np.column_stack([left, right])

        chunk = AudioChunk(data=stereo, timestamp=0.5, sample_rate=48000)
        result = normalize_chunk(chunk)

        assert result.sample_rate == 16000
        assert result.data.ndim == 1
        assert result.data.dtype == np.float32
        assert result.timestamp == 0.5
        # 4800 samples at 48kHz = 1600 at 16kHz
        assert len(result.data) == 1600
        # Average of 0.5 and -0.5 = 0.0
        np.testing.assert_allclose(result.data, 0.0, atol=0.05)


class TestStereoToMono:
    """Tests for the _stereo_to_mono helper."""

    def test_mono_passthrough(self) -> None:
        """1D mono data passes through unchanged."""
        data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = _stereo_to_mono(data)
        np.testing.assert_array_equal(result, data)

    def test_single_channel_2d(self) -> None:
        """2D single-channel data is squeezed to 1D."""
        data = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        result = _stereo_to_mono(data)
        assert result.ndim == 1
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])


class TestResample:
    """Tests for the _resample helper."""

    def test_same_rate_passthrough(self) -> None:
        """Same rate returns the same data."""
        data = np.zeros(1600, dtype=np.float32)
        result = _resample(data, 16000, 16000)
        np.testing.assert_array_equal(result, data)


class TestEnsureFloat32:
    """Tests for the _ensure_float32 helper."""

    def test_float32_passthrough(self) -> None:
        """float32 data passes through unchanged."""
        data = np.array([0.5, -0.5], dtype=np.float32)
        result = _ensure_float32(data)
        assert result is data

    def test_float64_conversion(self) -> None:
        """float64 data is converted to float32."""
        data = np.array([0.5, -0.5], dtype=np.float64)
        result = _ensure_float32(data)
        assert result.dtype == np.float32
