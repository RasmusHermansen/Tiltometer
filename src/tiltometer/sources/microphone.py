"""Local microphone audio source using sounddevice."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import janus
import sounddevice as sd

from tiltometer.sources.base import AudioChunk, AudioChunkMeta

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import numpy as np

logger = logging.getLogger(__name__)


class MicrophoneAudioStream:
    """Async iterator over audio from a local microphone.

    Wraps a janus async queue that receives audio data from
    the sounddevice InputStream callback.
    """

    def __init__(
        self,
        speaker_id: str,
        queue: Any,  # janus.AsyncQueue[np.ndarray | None]
        sample_rate: int,
        speaker_name: str | None = None,
    ) -> None:
        """Initialize the stream for a microphone input.

        Args:
            speaker_id: Speaker identifier for metadata.
            queue: Janus async queue receiving audio arrays.
            sample_rate: Native sample rate of the device.
            speaker_name: Human-readable speaker name, if known.
        """
        self._speaker_id = speaker_id
        self._queue = queue
        self._sample_rate = sample_rate
        self._speaker_name = speaker_name
        self._timestamp = 0.0

    def __aiter__(self) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Return async iterator.

        Returns:
            Async iterator yielding (AudioChunk, AudioChunkMeta) tuples.
        """
        return self._generate()

    async def _generate(
        self,
    ) -> AsyncIterator[tuple[AudioChunk, AudioChunkMeta]]:
        """Yield audio chunks from the queue.

        Yields:
            Tuples of (AudioChunk, AudioChunkMeta) for each received
            audio block. Stops when None sentinel is received.
        """
        meta = AudioChunkMeta(
            speaker_id=self._speaker_id,
            speaker_name=self._speaker_name,
            channel=None,
            source_type="microphone",
        )
        while True:
            data = await self._queue.get()
            if data is None:
                break
            # Squeeze (frames, 1) -> (frames,) for mono
            if data.ndim == 2 and data.shape[1] == 1:
                data = data.squeeze(axis=1)
            chunk = AudioChunk(
                data=data,
                timestamp=self._timestamp,
                sample_rate=self._sample_rate,
            )
            self._timestamp += len(data) / self._sample_rate
            yield chunk, meta


class MicrophoneAudioSource:
    """AudioSource implementation for local microphone input.

    Uses sounddevice to capture audio from a system microphone.
    A janus queue bridges the synchronous sounddevice callback
    to async iteration, following the same pattern as DiscordAudioSource.
    """

    def __init__(
        self,
        device: int | None = None,
        speaker_id: str = "speaker_0",
        speaker_name: str | None = None,
        channels: int = 1,
        blocksize: int = 1024,
    ) -> None:
        """Initialize with microphone device settings.

        Args:
            device: Sounddevice device index (None = system default;
                run ``python -m sounddevice`` to list devices).
            speaker_id: Identifier for the speaker.
            speaker_name: Human-readable speaker name.
            channels: Number of input channels (1 = mono).
            blocksize: Number of frames per callback block.
        """
        self._device = device
        self._speaker_id = speaker_id
        self._speaker_name = speaker_name
        self._channels = channels
        self._blocksize = blocksize
        self._connected = False
        self._queue: janus.Queue[np.ndarray | None] | None = None
        self._stream: sd.InputStream | None = None
        self._sample_rate: int = 0
        self._speaker_names: dict[str, str] = {}

    async def connect(self) -> None:
        """Open the microphone device and start capturing audio.

        Queries the device's native sample rate and starts a
        sounddevice InputStream. The normalizer handles resampling
        to 16 kHz downstream.

        Raises:
            RuntimeError: If already connected.
            sd.PortAudioError: If the device cannot be opened.
        """
        if self._connected:
            msg = "MicrophoneAudioSource is already connected"
            raise RuntimeError(msg)

        device_info = sd.query_devices(self._device, "input")
        self._sample_rate = int(device_info["default_samplerate"])

        self._queue = janus.Queue()
        self._stream = sd.InputStream(
            device=self._device,
            channels=self._channels,
            samplerate=self._sample_rate,
            blocksize=self._blocksize,
            dtype="float32",
            callback=self._audio_callback,
        )
        self._stream.start()
        self._connected = True
        logger.info(
            "Microphone source connected (device=%s, rate=%d Hz)",
            self._device,
            self._sample_rate,
        )

    async def disconnect(self) -> None:
        """Stop the microphone stream and clean up.

        Safe to call when not connected (no-op).
        """
        if not self._connected:
            return

        # Stop stream first to prevent callback race
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        # Then send sentinel to unblock async consumer and close queue
        if self._queue is not None:
            self._queue.sync_q.put(None)
            self._queue.close()
            await self._queue.wait_closed()
            self._queue = None

        self._connected = False
        logger.info("Microphone source disconnected")

    async def get_streams(self) -> list[MicrophoneAudioStream]:
        """Return a single stream for the microphone input.

        Returns:
            List containing one MicrophoneAudioStream.

        Raises:
            RuntimeError: If not connected.
        """
        if not self._connected or self._queue is None:
            msg = "MicrophoneAudioSource is not connected"
            raise RuntimeError(msg)

        speaker_name = self._speaker_name
        if self._speaker_id in self._speaker_names:
            speaker_name = self._speaker_names[self._speaker_id]

        return [
            MicrophoneAudioStream(
                speaker_id=self._speaker_id,
                queue=self._queue.async_q,
                sample_rate=self._sample_rate,
                speaker_name=speaker_name,
            )
        ]

    def is_connected(self) -> bool:
        """Check connection status.

        Returns:
            True if connected and streaming.
        """
        return self._connected

    def set_speaker_name(self, speaker_id: str, name: str) -> None:
        """Associate a human-readable name with a speaker ID.

        Args:
            speaker_id: Unique identifier for the speaker.
            name: Human-readable display name.
        """
        self._speaker_names[speaker_id] = name

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Sounddevice input callback — pushes audio to the janus queue.

        Called from the audio thread. Must not block.

        Args:
            indata: Input audio buffer (reused by sounddevice — must copy).
            frames: Number of frames in this block.
            time_info: Timing information (unused).
            status: Callback status flags.
        """
        if status:
            logger.warning("Microphone callback status: %s", status)
        queue = self._queue  # local snapshot avoids TOCTOU with disconnect()
        if queue is not None:
            queue.sync_q.put(indata.copy())
