"""Voice Activity Detection using Silero VAD.

Wraps the Silero VAD model with a state machine that accumulates audio
frames, detects speech boundaries, and emits complete speech segments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

    from tiltometer.config import TiltometerSettings

SAMPLE_RATE = 16000
WINDOW_SIZE = 512  # 32ms at 16kHz — required by Silero VAD


class SileroVAD:
    """Voice Activity Detection using the Silero VAD model.

    State machine that accumulates audio frames, detects speech boundaries,
    and emits complete speech segments. Processes audio in 512-sample
    windows (32ms at 16kHz).

    Args:
        settings: Application settings providing VAD thresholds.
    """

    def __init__(self, settings: TiltometerSettings) -> None:
        self._min_silence_samples = int(
            settings.vad_min_silence_ms * SAMPLE_RATE / 1000
        )
        self._max_speech_samples = int(settings.vad_max_speech_s * SAMPLE_RATE)
        self._min_segment_samples = int(settings.vad_min_segment_s * SAMPLE_RATE)
        self._model: Any = None
        self._speech_buffer: list[np.ndarray] = []
        self._speech_samples: int = 0
        self._silence_counter: int = 0
        self._is_speaking: bool = False
        self._sample_rate: int = SAMPLE_RATE
        self._pending_samples: np.ndarray = np.array([], dtype=np.float32)

    @property
    def is_speaking(self) -> bool:
        """Whether the VAD is currently in a speech segment."""
        return self._is_speaking

    def initialize(self) -> None:
        """Load the Silero VAD model.

        Uses the silero_vad package to load the pre-trained model.
        Must be called before feed() or flush().
        """
        import silero_vad

        self._model = silero_vad.load_silero_vad()

    def _get_speech_probability(self, window: np.ndarray) -> float:
        """Get speech probability for a 512-sample window.

        Args:
            window: Audio samples of exactly WINDOW_SIZE length.

        Returns:
            Speech probability between 0.0 and 1.0.
        """
        import torch

        tensor = torch.from_numpy(window)
        with torch.no_grad():
            result: torch.Tensor = self._model(tensor, self._sample_rate)
        return float(result.detach())

    def feed(
        self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE
    ) -> list[np.ndarray]:
        """Feed audio samples and return any completed speech segments.

        Processes audio in 512-sample windows for VAD inference.
        Speech segments are emitted when silence exceeds the minimum
        silence duration, or when speech exceeds the maximum duration.

        Args:
            samples: Float32 audio samples at the specified sample rate.
            sample_rate: Sample rate in Hz (must be 16000).

        Returns:
            List of completed speech segments as float32 numpy arrays.
        """
        if self._model is None:
            msg = "SileroVAD not initialized. Call initialize() first."
            raise RuntimeError(msg)

        # Prepend any leftover samples from the previous call
        if len(self._pending_samples) > 0:
            all_samples = np.concatenate([self._pending_samples, samples])
        else:
            all_samples = samples

        completed_segments: list[np.ndarray] = []
        offset = 0

        while offset + WINDOW_SIZE <= len(all_samples):
            window = all_samples[offset : offset + WINDOW_SIZE]
            prob = self._get_speech_probability(window)

            if prob > 0.5:
                # Speech detected
                if not self._is_speaking:
                    self._is_speaking = True
                self._speech_buffer.append(window)
                self._speech_samples += WINDOW_SIZE
                self._silence_counter = 0

                # Force-emit if max speech duration exceeded
                if self._speech_samples >= self._max_speech_samples:
                    segment = self._emit_segment()
                    if segment is not None:
                        completed_segments.append(segment)
            elif self._is_speaking:
                # Silence while speaking — accumulate and count
                self._speech_buffer.append(window)
                self._speech_samples += WINDOW_SIZE
                self._silence_counter += WINDOW_SIZE

                if self._silence_counter >= self._min_silence_samples:
                    # Enough silence — emit the segment
                    segment = self._emit_segment()
                    if segment is not None:
                        completed_segments.append(segment)

            offset += WINDOW_SIZE

        # Save leftover samples for next call
        self._pending_samples = all_samples[offset:].copy()

        return completed_segments

    def flush(self) -> list[np.ndarray]:
        """Flush any remaining buffered speech.

        Returns:
            List of remaining speech segments (0 or 1 items).
        """
        segments: list[np.ndarray] = []
        if self._speech_buffer:
            segment = self._emit_segment()
            if segment is not None:
                segments.append(segment)
        self._pending_samples = np.array([], dtype=np.float32)
        return segments

    def reset(self) -> None:
        """Reset all internal state.

        Clears the speech buffer, silence counter, and pending samples.
        Does not unload the model.
        """
        self._speech_buffer = []
        self._speech_samples = 0
        self._silence_counter = 0
        self._is_speaking = False
        self._pending_samples = np.array([], dtype=np.float32)

    def _emit_segment(self) -> np.ndarray | None:
        """Concatenate buffered speech and reset state.

        Returns:
            The concatenated speech segment if it meets the minimum
            length requirement, otherwise None.
        """
        if not self._speech_buffer:
            return None

        segment = np.concatenate(self._speech_buffer)

        # Reset state
        self._speech_buffer = []
        self._speech_samples = 0
        self._silence_counter = 0
        self._is_speaking = False

        # Discard segments shorter than minimum
        if len(segment) < self._min_segment_samples:
            return None

        return segment
