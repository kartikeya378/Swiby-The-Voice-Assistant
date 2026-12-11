"""In-memory microphone capture using sounddevice with adaptive device & rate handling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import queue
import threading
from typing import Any
import wave

import numpy as np
import sounddevice as sd

from core.config import AudioConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioDeviceSnapshot:
    """Snapshot of the active Windows default input/output audio devices."""

    input_name: str | None
    input_sample_rate: float | None
    output_name: str | None
    output_sample_rate: float | None


def clear_audio_buffer(buffer: np.ndarray | None) -> None:
    """Zero out an in-memory audio buffer so raw voice data is not retained."""
    if buffer is None:
        return
    if buffer.flags.writeable:
        buffer.fill(0)


def save_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write mono float32 samples as a 16-bit PCM WAV file for opt-in debugging."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1D float32 audio from src_rate to dst_rate in memory."""
    if src_rate == dst_rate or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    new_len = max(1, round(samples.size * dst_rate / src_rate))
    old_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(new_x, old_x, samples).astype(np.float32)


def remove_low_freq_rumble(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Subtract DC offset and slow (<80 Hz) fan/desk rumble without touching flat test buffers."""
    if audio.size < 32 or float(np.std(audio)) < 1e-6:
        return audio
    win = max(16, round(sample_rate / 80.0))
    if audio.size <= win:
        centered = (audio - float(np.mean(audio))).astype(np.float32, copy=False)
        if audio.flags.writeable:
            audio[:] = centered
            return audio
        return centered
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(audio.astype(np.float64, copy=False), (pad_l, pad_r), mode="edge")
    csum = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(padded)))
    baseline = ((csum[win:] - csum[:-win]) / float(win)).astype(np.float32)
    if audio.flags.writeable:
        np.subtract(audio, baseline, out=audio)
        return audio
    return (audio - baseline).astype(np.float32)


def normalize_audio(
    audio: np.ndarray,
    target_peak: float = 0.7,
    max_gain: float = 6.0,
) -> np.ndarray:
    """Boost quiet/distant speech in-place up to max_gain without clipping or attenuating."""
    if audio.size == 0 or target_peak <= 0.0 or max_gain <= 1.0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio
    gain = min(max_gain, target_peak / peak)
    if gain <= 1.0:
        return audio
    if audio.flags.writeable:
        np.multiply(audio, gain, out=audio)
        np.clip(audio, -1.0, 1.0, out=audio)
        return audio
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


_HEADSET_INPUT_KEYWORDS: tuple[str, ...] = (
    "headset",
    "hands-free",
    "jack mic",
    "external",
    "headphone",
    "earphone",
    "buds",
    "airpods",
    "usb",
    "bluetooth",
)
_LOOPBACK_INPUT_KEYWORDS: tuple[str, ...] = (
    "stereo mix",
    "what u hear",
    "loopback",
    "wave out",
)
_VIRTUAL_INPUT_NAMES: tuple[str, ...] = (
    "microsoft sound mapper",
    "primary sound capture",
) + _LOOPBACK_INPUT_KEYWORDS


def select_preferred_input_device(
    config: AudioConfig,
) -> tuple[int | None, str | None, float | None]:
    """Select active headset mic, or real hardware mic when Windows default is Stereo Mix."""
    if config.input_device is not None or not config.auto_adapt_devices:
        return None, None, None
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception:
        return None, None, None

    if isinstance(devices, dict) or isinstance(hostapis, dict):
        return None, None, None

    host_priority: dict[int, int] = {}
    for idx, host in enumerate(hostapis):
        hname = str(host.get("name", "")).lower()
        if "wdm-ks" in hname:
            host_priority[idx] = -1
        elif "wasapi" in hname:
            host_priority[idx] = 3
        elif "directsound" in hname:
            host_priority[idx] = 2
        elif "mme" in hname:
            host_priority[idx] = 1
        else:
            host_priority[idx] = 0

    best_headset_score: tuple[int, int] | None = None
    best_headset: tuple[int, str, float] | None = None
    best_mic_score: tuple[int, int] | None = None
    best_mic: tuple[int, str, float] | None = None

    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        name = str(dev.get("name", ""))
        name_lower = name.lower()
        if any(v in name_lower for v in _VIRTUAL_INPUT_NAMES):
            continue
        h_idx = int(dev.get("hostapi", -1))
        h_prio = host_priority.get(h_idx, 0)
        if h_prio < 0:
            continue

        if any(kw in name_lower for kw in _HEADSET_INPUT_KEYWORDS):
            kw_bonus = (
                2
                if ("headset" in name_lower or "hands-free" in name_lower or "jack mic" in name_lower)
                else 1
            )
            candidate_score = (kw_bonus, h_prio)
            if best_headset_score is None or candidate_score > best_headset_score:
                best_headset_score = candidate_score
                best_headset = (idx, name, float(dev.get("default_samplerate", 16000.0)))
        else:
            mic_bonus = 1 if ("mic" in name_lower or "array" in name_lower) else 0
            mic_score = (mic_bonus, h_prio)
            if best_mic_score is None or mic_score > best_mic_score:
                best_mic_score = mic_score
                best_mic = (idx, name, float(dev.get("default_samplerate", 16000.0)))

    if best_headset is not None:
        return best_headset

    # Avoid recording desktop output when Windows default input is set to Stereo Mix / loopback.
    try:
        default_in_idx = sd.default.device[0] if sd.default.device is not None else None
        if isinstance(default_in_idx, int) and 0 <= default_in_idx < len(devices):
            default_name = str(devices[default_in_idx].get("name", "")).lower()
            if any(v in default_name for v in _VIRTUAL_INPUT_NAMES) and best_mic is not None:
                return best_mic
    except Exception:
        pass

    return None, None, None


def get_default_devices(refresh: bool = False) -> AudioDeviceSnapshot:
    """Query default input/output devices, optionally re-initializing PortAudio."""
    if refresh:
        try:
            sd._terminate()
            sd._initialize()
        except Exception as exc:
            logger.warning("PortAudio refresh failed: %s", exc)

    in_name: str | None = None
    in_sr: float | None = None
    out_name: str | None = None
    out_sr: float | None = None

    try:
        in_info = sd.query_devices(kind="input")
        in_name = str(in_info["name"])
        in_sr = float(in_info["default_samplerate"])
    except Exception:
        pass

    try:
        out_info = sd.query_devices(kind="output")
        out_name = str(out_info["name"])
        out_sr = float(out_info["default_samplerate"])
    except Exception:
        pass

    return AudioDeviceSnapshot(
        input_name=in_name,
        input_sample_rate=in_sr,
        output_name=out_name,
        output_sample_rate=out_sr,
    )


class AudioCapture:
    """Persistent mono microphone stream with ring-buffer pre-roll and queue."""

    def __init__(
        self,
        config: AudioConfig,
        max_queue_chunks: int = 256,
        device: int | str | None = None,
    ) -> None:
        self._config = config
        self._explicit_device = device
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks)
        ring_chunks = max(
            1,
            math.ceil((config.ring_buffer_seconds * config.sample_rate) / config.block_size),
        )
        self._ring_buffer: deque[np.ndarray] = deque(maxlen=ring_chunks)
        self._ring_lock = threading.Lock()
        self._stream: sd.InputStream | None = None
        self._stream_sample_rate: int = config.sample_rate
        self._resample_buffer: np.ndarray = np.empty(0, dtype=np.float32)
        self._open_count: int = 0
        self._reopen_count: int = 0
        self._active_device_idx: int | None = None
        self._active_device_name: str | None = None
        self._active_device_key: tuple[int | None, str | None] = (None, None)

    @property
    def open_count(self) -> int:
        """Total number of times the PortAudio input stream has been opened."""
        return self._open_count

    @property
    def reopen_count(self) -> int:
        """Number of times the stream was reopened after startup."""
        return self._reopen_count

    @property
    def active_device_index(self) -> int | None:
        """Device index currently bound to the input stream, if known."""
        return self._active_device_idx

    @property
    def active_device_name(self) -> str | None:
        """Human-readable name of the active input device."""
        return self._active_device_name

    @property
    def active_sample_rate(self) -> int:
        """Hardware sample rate used by the open input stream."""
        return self._stream_sample_rate

    @property
    def is_open(self) -> bool:
        """Return True while an InputStream handle is held open."""
        return self._stream is not None

    def _append_ring_chunk(self, chunk: np.ndarray) -> None:
        ring_copy = np.array(chunk, dtype=np.float32, copy=True)
        with self._ring_lock:
            if self._ring_buffer.maxlen and len(self._ring_buffer) >= self._ring_buffer.maxlen:
                evicted = self._ring_buffer.popleft()
                clear_audio_buffer(evicted)
            self._ring_buffer.append(ring_copy)

    def _enqueue_chunk(self, chunk: np.ndarray) -> None:
        self._append_ring_chunk(chunk)
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            try:
                stale = self._queue.get_nowait()
                clear_audio_buffer(stale)
            except queue.Empty:
                pass
            self._queue.put_nowait(chunk)

    def get_pre_roll(self, seconds: float | None = None) -> np.ndarray | None:
        """Return up to ``seconds`` of recent mono audio from the ring buffer."""
        dur = self._config.pre_roll_seconds if seconds is None else seconds
        if dur <= 0.0:
            return None
        needed_samples = int(round(dur * self._config.sample_rate))
        if needed_samples <= 0:
            return None
        with self._ring_lock:
            if not self._ring_buffer:
                return None
            chunks = [np.array(item, dtype=np.float32, copy=True) for item in self._ring_buffer]
        combined = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        for item in chunks:
            clear_audio_buffer(item)
        if combined.size > needed_samples:
            tail = np.array(combined[-needed_samples:], dtype=np.float32, copy=True)
            clear_audio_buffer(combined)
            return tail
        return np.array(combined, dtype=np.float32, copy=True)

    def drain_pending(self, clear_ring: bool = False) -> int:
        """Drop queued audio (and optionally ring buffer) without closing the stream."""
        drained = 0
        clear_audio_buffer(self._resample_buffer)
        self._resample_buffer = np.empty(0, dtype=np.float32)
        while True:
            try:
                chunk = self._queue.get_nowait()
                clear_audio_buffer(chunk)
                drained += 1
            except queue.Empty:
                break
        if clear_ring:
            with self._ring_lock:
                while self._ring_buffer:
                    clear_audio_buffer(self._ring_buffer.popleft())
        return drained

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        _time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Copy mono samples (resampling if needed) into fixed block_size chunks."""
        if status:
            logger.warning("Audio input status: %s", status)
        if frames <= 0:
            return

        mono = np.array(indata[:, 0], dtype=np.float32, copy=True)
        if self._stream_sample_rate == self._config.sample_rate and mono.size == self._config.block_size:
            self._enqueue_chunk(mono)
            return

        resampled = resample_linear(mono, self._stream_sample_rate, self._config.sample_rate)
        combined = (
            np.concatenate((self._resample_buffer, resampled))
            if self._resample_buffer.size > 0
            else resampled
        )
        block = self._config.block_size
        offset = 0
        while offset + block <= combined.size:
            self._enqueue_chunk(np.array(combined[offset : offset + block], dtype=np.float32, copy=True))
            offset += block
        self._resample_buffer = combined[offset:].copy()

    def _open_stream(
        self,
        sample_rate: int,
        block_size: int,
        device: int | str | None = None,
    ) -> sd.InputStream:
        if device is not None:
            target_device: int | str | None = device
        elif self._explicit_device is not None:
            target_device = self._explicit_device
        else:
            target_device = self._config.input_device
        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=self._config.channels,
            dtype=self._config.dtype,
            blocksize=block_size,
            device=target_device,
            callback=self._callback,
        )
        stream.start()
        return stream

    def _record_open_state(
        self,
        *,
        device_idx: int | None,
        device_name: str | None,
        sample_rate: int,
        reason: str,
    ) -> None:
        self._open_count += 1
        self._active_device_idx = device_idx
        self._active_device_name = device_name
        self._active_device_key = (device_idx, device_name)
        logger.debug(
            "Audio input stream opened (open_count=%d, reopen_count=%d, reason=%s, device=%r, rate=%d Hz).",
            self._open_count,
            self._reopen_count,
            reason,
            device_name or device_idx or "default",
            sample_rate,
        )

    def start(self, reason: str = "startup") -> None:
        """Open and start the sounddevice InputStream, adapting to device sample rates."""
        if self._stream is not None:
            return
        self._resample_buffer = np.empty(0, dtype=np.float32)
        target_sr = self._config.sample_rate
        target_block = self._config.block_size
        pref_idx: int | None = None
        pref_name: str | None = None
        pref_sr: float | None = None
        if self._explicit_device is not None:
            chosen_device: int | str | None = self._explicit_device
            try:
                dev_info = sd.query_devices(self._explicit_device, kind="input")
                pref_name = str(dev_info.get("name", self._explicit_device))
                pref_sr = float(dev_info.get("default_samplerate", target_sr))
                if isinstance(self._explicit_device, int):
                    pref_idx = self._explicit_device
            except Exception:
                pref_name = str(self._explicit_device)
        else:
            pref_idx, pref_name, pref_sr = select_preferred_input_device(self._config)
            chosen_device = pref_idx if pref_idx is not None else self._config.input_device

        try:
            self._stream_sample_rate = target_sr
            self._stream = self._open_stream(target_sr, target_block, device=chosen_device)
            self._record_open_state(
                device_idx=pref_idx,
                device_name=pref_name,
                sample_rate=target_sr,
                reason=reason,
            )
            if pref_name is not None:
                logger.info("Opened headset/external input '%s' at %d Hz.", pref_name, target_sr)
            return
        except sd.PortAudioError as first_err:
            if not self._config.auto_adapt_devices:
                raise
            logger.warning("Input open at %d Hz failed (%s); adapting device...", target_sr, first_err)

        snap = get_default_devices(refresh=self._explicit_device is None and self._config.input_device is None)
        if self._explicit_device is None:
            pref_idx, pref_name, pref_sr = select_preferred_input_device(self._config)
            chosen_device = pref_idx if pref_idx is not None else self._config.input_device
        try:
            self._stream_sample_rate = target_sr
            self._stream = self._open_stream(target_sr, target_block, device=chosen_device)
            self._record_open_state(
                device_idx=pref_idx,
                device_name=pref_name or snap.input_name,
                sample_rate=target_sr,
                reason=f"{reason}:adapted",
            )
            return
        except sd.PortAudioError:
            fallback_sr = int(pref_sr or snap.input_sample_rate or 48000)
            if fallback_sr == target_sr:
                fallback_sr = int(snap.input_sample_rate or 48000)
                if fallback_sr == target_sr:
                    fallback_sr = 48000
            fallback_block = max(1, round(target_block * fallback_sr / target_sr))
            self._stream_sample_rate = fallback_sr
            resolved_name = pref_name or snap.input_name or "default"
            logger.info(
                "Opening input device '%s' at native %d Hz and resampling to %d Hz.",
                resolved_name,
                fallback_sr,
                target_sr,
            )
            self._stream = self._open_stream(
                fallback_sr, fallback_block, device=chosen_device
            )
            self._record_open_state(
                device_idx=pref_idx,
                device_name=resolved_name,
                sample_rate=fallback_sr,
                reason=f"{reason}:resampled",
            )

    def reopen(self, reason: str) -> None:
        """Close and reopen the stream with a logged reason."""
        logger.info("Reopening audio input stream (reason=%s).", reason)
        self.stop()
        self._reopen_count += 1
        self.start(reason=reason)

    def check_device_change(self) -> str | None:
        """Return a reason string if the stream died or preferred device changed."""
        if self._stream is not None and not self._stream.active:
            return "stream_inactive"
        if self._explicit_device is not None or not self._config.auto_adapt_devices:
            return None
        pref_idx, pref_name, _ = select_preferred_input_device(self._config)
        new_key = (pref_idx, pref_name)
        if self._open_count > 0 and new_key != self._active_device_key:
            return f"preferred_device_changed:{self._active_device_name!r}->{pref_name!r}"
        return None

    def stop(self) -> None:
        """Stop, close, and drain any queued raw audio and ring buffers."""
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            finally:
                self._stream = None
        self.drain_pending(clear_ring=True)

    def read_chunk(self, timeout: float = 0.5) -> np.ndarray | None:
        """Return the next captured audio chunk, or raise PortAudioError if device lost."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            if (
                self._config.auto_adapt_devices
                and self._stream is not None
                and not self._stream.active
            ):
                raise sd.PortAudioError("Audio input device became inactive.")
            return None

    def __enter__(self) -> AudioCapture:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()
