"""Audio normalization functions for the Tiltometer pipeline.

Provides pure functions to normalize audio chunks to a canonical format:
16kHz mono float32 PCM.
"""

from __future__ import annotations

import numpy as np
import soxr

from tiltometer.sources.base import AudioChunk

TARGET_SAMPLE_RATE = 16000


def normalize_chunk(chunk: AudioChunk) -> AudioChunk:
    """Normalize an audio chunk to 16kHz mono float32.

    Handles:
        - Stereo to mono conversion (channel averaging)
        - Resampling via soxr to 16kHz
        - int16 to float32 conversion

    If the chunk is already 16kHz mono float32, returns an equivalent chunk
    with no unnecessary copies.

    Args:
        chunk: The audio chunk to normalize.

    Returns:
        A new AudioChunk with normalized audio data.
    """
    data = chunk.data

    # Convert int16 to float32
    data = _ensure_float32(data)

    # Convert stereo to mono
    data = _stereo_to_mono(data)

    # Resample to target rate
    if chunk.sample_rate != TARGET_SAMPLE_RATE:
        data = _resample(data, chunk.sample_rate, TARGET_SAMPLE_RATE)

    # If nothing changed, return without allocating a new dataclass
    if data is chunk.data and chunk.sample_rate == TARGET_SAMPLE_RATE:
        return chunk

    return AudioChunk(
        data=data,
        timestamp=chunk.timestamp,
        sample_rate=TARGET_SAMPLE_RATE,
    )


def _stereo_to_mono(data: np.ndarray) -> np.ndarray:
    """Average stereo channels to mono.

    Args:
        data: Audio samples, either 1D (mono) or 2D (multi-channel).

    Returns:
        1D float32 array of mono audio samples.
    """
    if data.ndim == 2 and data.shape[1] >= 2:
        result: np.ndarray = data.mean(axis=1).astype(np.float32)
        return result
    if data.ndim == 2 and data.shape[1] == 1:
        squeezed: np.ndarray = data.squeeze(axis=1)
        return squeezed
    return data


def _resample(data: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Resample audio using soxr.

    Args:
        data: 1D float32 audio samples.
        from_rate: Source sample rate in Hz.
        to_rate: Target sample rate in Hz.

    Returns:
        Resampled float32 audio samples.
    """
    if from_rate == to_rate:
        return data
    resampled: np.ndarray = soxr.resample(data, from_rate, to_rate)
    return resampled.astype(np.float32)


def _ensure_float32(data: np.ndarray) -> np.ndarray:
    """Convert int16 audio to float32 in the range [-1.0, 1.0].

    Args:
        data: Audio samples, potentially int16.

    Returns:
        Float32 audio samples normalized to [-1.0, 1.0].
    """
    if data.dtype == np.int16:
        return (data.astype(np.float32)) / 32768.0
    if data.dtype != np.float32:
        return data.astype(np.float32)
    return data
