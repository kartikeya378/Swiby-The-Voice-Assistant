"""In-memory microphone capture using sounddevice with adaptive device & rate handling."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import queue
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
    """Context-managed mono microphone stream yielding fixed-size float32 chunks."""

    def __init__(self, config: AudioConfig, max_queue_chunks: int = 256) -> None:
        self._config = config
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks)
        self._stream: sd.InputStream | None = None
        self._stream_sample_rate: int = config.sample_rate
        self._resample_buffer: np.ndarray = np.empty(0, dtype=np.float32)

    def _enqueue_chunk(self, chunk: np.ndarray) -> None:
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            try:
                stale = self._queue.get_nowait()
                clear_audio_buffer(stale)
            except queue.Empty:
                pass
            self._queue.put_nowait(chunk)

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
        target_device = self._config.input_device if device is None else device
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

    def start(self) -> None:
        """Open and start the sounddevice InputStream, adapting to device sample rates."""
        if self._stream is not None:
            return
        self._resample_buffer = np.empty(0, dtype=np.float32)
        target_sr = self._config.sample_rate
        target_block = self._config.block_size
        pref_idx, pref_name, pref_sr = select_preferred_input_device(self._config)
        chosen_device: int | str | None = (
            pref_idx if pref_idx is not None else self._config.input_device
        )

        try:
            self._stream_sample_rate = target_sr
            self._stream = self._open_stream(target_sr, target_block, device=chosen_device)
            if pref_name is not None:
                logger.info("Opened headset/external input '%s' at %d Hz.", pref_name, target_sr)
            return
        except sd.PortAudioError as first_err:
            if not self._config.auto_adapt_devices:
                raise
            logger.warning("Input open at %d Hz failed (%s); adapting device...", target_sr, first_err)

        snap = get_default_devices(refresh=self._config.input_device is None)
        pref_idx, pref_name, pref_sr = select_preferred_input_device(self._config)
        chosen_device = pref_idx if pref_idx is not None else self._config.input_device
        try:
            self._stream_sample_rate = target_sr
            self._stream = self._open_stream(target_sr, target_block, device=chosen_device)
            return
        except sd.PortAudioError:
            fallback_sr = int(pref_sr or snap.input_sample_rate or 48000)
            if fallback_sr == target_sr:
                fallback_sr = int(snap.input_sample_rate or 48000)
                if fallback_sr == target_sr:
                    fallback_sr = 48000
            fallback_block = max(1, round(target_block * fallback_sr / target_sr))
            self._stream_sample_rate = fallback_sr
            logger.info(
                "Opening input device '%s' at native %d Hz and resampling to %d Hz.",
                pref_name or snap.input_name or "default",
                fallback_sr,
                target_sr,
            )
            self._stream = self._open_stream(
                fallback_sr, fallback_block, device=chosen_device
            )

    def stop(self) -> None:
        """Stop, close, and drain any queued raw audio chunks."""
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            finally:
                self._stream = None
        clear_audio_buffer(self._resample_buffer)
        self._resample_buffer = np.empty(0, dtype=np.float32)
        while not self._queue.empty():
            try:
                chunk = self._queue.get_nowait()
                clear_audio_buffer(chunk)
            except queue.Empty:
                break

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
