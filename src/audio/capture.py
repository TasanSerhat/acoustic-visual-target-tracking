"""ReSpeaker Mic Array v2.0 live 6-channel 16 kHz capture interface (v1.4.3).

Channel mapping for ReSpeaker 6-channel raw firmware:
  ch 0: processed ASR audio (ignored by DOA/classifier)
  ch 1-4: 4 raw MEMS microphones (used for GCC-PHAT DOA; ch 1 used for classifier)
  ch 5: playback/reference (ignored)

The audio_device_id MUST be selected explicitly from configs/system.yaml; the OS
default device or webcam microphone is never silently used.
"""

from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
from time import monotonic
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class AudioBlock:
    """One raw multichannel audio block with host monotonic interval timestamps."""

    samples: np.ndarray  # shape: (block_size, total_channels), float32
    t_start: float
    t_end: float


class AudioWindowBuffer:
    """Assemble fixed-length overlapping windows from streaming blocks (hardware-independent)."""

    def __init__(self, *, window_size: int, hop_size: int, channels: int, sample_rate: int) -> None:
        if window_size < 1 or hop_size < 1 or hop_size > window_size or channels < 1 or sample_rate < 1:
            raise ValueError("Invalid audio window buffer parameters")
        self.window_size = window_size
        self.hop_size = hop_size
        self.channels = channels
        self.sample_rate = sample_rate
        self.reset()

    def reset(self) -> None:
        self._buffer = np.zeros((0, self.channels), dtype=np.float32)
        self._last_end_t: float | None = None

    def push(self, block: AudioBlock) -> list[tuple[np.ndarray, float, float]]:
        """Append block and return all ready (window, t_start, t_end) tuples."""
        arr = np.asarray(block.samples, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.channels:
            raise ValueError(f"Expected 2D block with {self.channels} channels")
        self._buffer = np.concatenate((self._buffer, arr), axis=0) if len(self._buffer) else arr.copy()
        self._last_end_t = float(block.t_end)
        ready: list[tuple[np.ndarray, float, float]] = []
        while len(self._buffer) >= self.window_size:
            remaining_after = len(self._buffer) - self.window_size
            t_end = self._last_end_t - remaining_after / self.sample_rate
            t_start = max(0.0, t_end - self.window_size / self.sample_rate)
            ready.append((self._buffer[:self.window_size].copy(), t_start, t_end))
            self._buffer = self._buffer[self.hop_size:]
        return ready


class ReSpeakerCapture:
    """Bounded-queue sounddevice InputStream wrapper for ReSpeaker Mic Array v2.0."""

    def __init__(
        self,
        *,
        device_id: int | str,
        sample_rate: int = 16000,
        channels: int = 6,
        block_size: int = 512,
        max_queue_seconds: float = 0.5,
        on_raw_block: Callable[[AudioBlock], None] | None = None,
    ) -> None:
        if device_id is None:
            raise ValueError(
                "audio_device_id must be explicitly set to the ReSpeaker device in configs/system.yaml; "
                "default/camera microphone fallback is forbidden."
            )
        if sample_rate <= 0 or channels < 4 or block_size <= 0 or max_queue_seconds <= 0:
            raise ValueError("Invalid ReSpeaker capture parameters")
        self.device_id = device_id
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size
        self.max_blocks = max(1, int(round(max_queue_seconds * sample_rate / block_size)))
        self._queue: Queue[AudioBlock] = Queue(maxsize=self.max_blocks)
        self._on_raw_block = on_raw_block
        self._stream = None
        self.overflow_count = 0
        self.status_warnings: deque[str] = deque(maxlen=20)

    def _callback(self, indata, frames, time_info, status) -> None:
        t_end = monotonic()
        t_start = max(0.0, t_end - frames / self.sample_rate)
        if status:
            self.status_warnings.append(str(status))
        block = AudioBlock(np.array(indata, dtype=np.float32, copy=True), t_start, t_end)
        if self._on_raw_block is not None:
            self._on_raw_block(block)
        try:
            self._queue.put_nowait(block)
        except Full:
            # Drop oldest audio so stale cues are never emitted after a stall.
            try:
                self._queue.get_nowait()
            except Empty:
                pass
            self.overflow_count += 1
            try:
                self._queue.put_nowait(block)
            except Full:
                pass

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        self._stream = sd.InputStream(
            device=self.device_id,
            channels=self.channels,
            samplerate=self.sample_rate,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._callback,
        )
        self._stream.start()

    def read_block(self, timeout: float = 0.05) -> AudioBlock | None:
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def flush(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None
        self.flush()

    def __enter__(self) -> "ReSpeakerCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
