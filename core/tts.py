"""Offline text-to-speech using Piper with adaptive pyttsx3 fallback."""

from __future__ import annotations

import logging
import threading
from typing import Any, Protocol

import numpy as np
import sounddevice as sd

from core.audio import get_default_devices, resample_linear
from core.config import TtsConfig

logger = logging.getLogger(__name__)


class TTSEngine(Protocol):
    """Common interface for Swiby speech synthesizers."""

    name: str

    def speak(self, text: str) -> None:
        """Speak the given text aloud."""

    def refresh_output_device(self) -> None:
        """Adapt to any newly connected/disconnected default output device."""


class PiperTTS:
    """In-memory Piper neural TTS played directly via sounddevice."""

    name = "piper"

    def __init__(
        self,
        config: TtsConfig,
        output_device: int | str | None = None,
        auto_adapt_devices: bool = True,
        voice: Any | None = None,
    ) -> None:
        self._output_device = output_device
        self._auto_adapt = auto_adapt_devices
        if voice is not None:
            self._voice = voice
        else:
            try:
                from piper_tts.voice import PiperVoice
            except ImportError:
                from piper.voice import PiperVoice

            cfg_arg = str(config.piper_config_path) if config.piper_config_path.is_file() else None
            self._voice = PiperVoice.load(str(config.piper_model_path), config_path=cfg_arg)

    def refresh_output_device(self) -> None:
        """PortAudio refreshes output routing between calls when auto-adapting."""
        if self._auto_adapt and self._output_device is None:
            get_default_devices(refresh=False)

    def _play_waveform(self, waveform: np.ndarray, sample_rate: int) -> None:
        try:
            sd.play(waveform, samplerate=sample_rate, device=self._output_device)
            sd.wait()
        except sd.PortAudioError:
            if not self._auto_adapt:
                raise
            snap = get_default_devices(refresh=self._output_device is None)
            try:
                sd.play(waveform, samplerate=sample_rate, device=self._output_device)
                sd.wait()
            except sd.PortAudioError:
                target_sr = int(snap.output_sample_rate or 48000)
                float_wav = waveform.astype(np.float32) / 32768.0
                resampled = resample_linear(float_wav, sample_rate, target_sr)
                pcm16 = np.clip(resampled * 32767.0, -32768, 32767).astype(np.int16)
                sd.play(pcm16, samplerate=target_sr, device=self._output_device)
                sd.wait()

    def speak(self, text: str) -> None:
        """Synthesize text to PCM in memory and play it through speakers."""
        cleaned = text.strip()
        if not cleaned:
            return

        audio_chunks: list[np.ndarray] = []
        sample_rate = getattr(getattr(self._voice, "config", None), "sample_rate", 22050)

        if hasattr(self._voice, "synthesize_stream_raw"):
            for raw_bytes in self._voice.synthesize_stream_raw(cleaned):
                pcm = np.frombuffer(raw_bytes, dtype=np.int16)
                if pcm.size:
                    audio_chunks.append(pcm)
        else:
            for chunk in self._voice.synthesize(cleaned):
                sample_rate = getattr(chunk, "sample_rate", sample_rate)
                if hasattr(chunk, "audio_int16_bytes"):
                    pcm = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
                elif hasattr(chunk, "audio_float_array"):
                    pcm = np.clip(chunk.audio_float_array * 32767.0, -32768, 32767).astype(
                        np.int16
                    )
                else:
                    pcm = np.frombuffer(bytes(chunk), dtype=np.int16)
                if pcm.size:
                    audio_chunks.append(pcm)

        if not audio_chunks:
            return
        waveform = np.concatenate(audio_chunks)
        self._play_waveform(waveform, sample_rate)


class Pyttsx3TTS:
    """Offline Windows SAPI5 fallback TTS that adapts to default output changes."""

    name = "pyttsx3"

    def __init__(
        self,
        config: TtsConfig,
        output_device: int | str | None = None,
        auto_adapt_devices: bool = True,
        engine: Any | None = None,
    ) -> None:
        self._config = config
        self._output_device = output_device
        self._auto_adapt = auto_adapt_devices
        self._lock = threading.Lock()
        self._custom_engine = engine is not None
        self._engine = engine if engine is not None else self._build_engine()
        self._engine.setProperty("rate", config.pyttsx3_rate)
        self._engine.setProperty("volume", config.pyttsx3_volume)
        self._last_output_name: str | None = (
            get_default_devices(refresh=False).output_name
            if (auto_adapt_devices and output_device is None and engine is None)
            else None
        )

    def _build_engine(self) -> Any:
        import pyttsx3

        eng = pyttsx3.init()
        eng.setProperty("rate", self._config.pyttsx3_rate)
        eng.setProperty("volume", self._config.pyttsx3_volume)
        return eng

    def refresh_output_device(self) -> None:
        """Re-initialize SAPI5 engine when the Windows default output device changes."""
        if self._custom_engine or not self._auto_adapt or self._output_device is not None:
            return
        current_output = get_default_devices(refresh=False).output_name
        if current_output != self._last_output_name:
            logger.info(
                "TTS output device changed (%s -> %s); refreshing SAPI5.",
                self._last_output_name,
                current_output,
            )
            with self._lock:
                self._engine = self._build_engine()
                self._last_output_name = current_output

    def speak(self, text: str) -> None:
        """Speak text synchronously under a lock, adapting if audio endpoint changed."""
        cleaned = text.strip()
        if not cleaned:
            return
        self.refresh_output_device()
        with self._lock:
            try:
                self._engine.say(cleaned)
                self._engine.runAndWait()
            except Exception as exc:
                if self._custom_engine or not self._auto_adapt:
                    raise
                logger.warning("TTS playback error (%s); re-initializing SAPI5...", exc)
                self._engine = self._build_engine()
                self._last_output_name = get_default_devices(refresh=False).output_name
                self._engine.say(cleaned)
                self._engine.runAndWait()


def create_tts(
    config: TtsConfig,
    output_device: int | str | None = None,
    auto_adapt_devices: bool = True,
) -> TTSEngine:
    """Initialize Piper TTS when available, falling back to pyttsx3 otherwise."""
    if config.engine.lower() == "piper":
        if config.piper_model_path.is_file():
            try:
                return PiperTTS(
                    config,
                    output_device=output_device,
                    auto_adapt_devices=auto_adapt_devices,
                )
            except Exception as exc:
                logger.warning("Failed to initialize Piper TTS (%s); falling back.", exc)
        else:
            logger.info(
                "Piper model not found at %s; falling back to %s.",
                config.piper_model_path,
                config.fallback_engine,
            )

    if config.fallback_engine.lower() == "pyttsx3" or config.engine.lower() == "pyttsx3":
        return Pyttsx3TTS(
            config,
            output_device=output_device,
            auto_adapt_devices=auto_adapt_devices,
        )

    raise RuntimeError(
        f"No usable TTS engine configured (engine={config.engine}, fallback={config.fallback_engine})."
    )
