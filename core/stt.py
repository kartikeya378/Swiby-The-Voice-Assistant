"""Offline speech-to-text using faster-whisper on CPU (int8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.config import SttConfig


@dataclass(frozen=True)
class TranscriptionResult:
    """Transcript text paired with Whisper language detection metadata."""

    text: str
    language: str | None
    language_probability: float | None


class WhisperSTT:
    """Transcribes in-memory 16 kHz float32 audio buffers via faster-whisper."""

    def __init__(self, config: SttConfig, model: Any | None = None) -> None:
        self._config = config
        if model is not None:
            self._model = model
        else:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                config.model_size,
                device=config.device,
                compute_type=config.compute_type,
            )

    def transcribe_with_info(self, audio: np.ndarray) -> TranscriptionResult:
        """Return transcript text and detected language metadata for 16 kHz float32 audio."""
        if audio.size == 0:
            return TranscriptionResult(text="", language=None, language_probability=None)

        samples = np.ascontiguousarray(audio, dtype=np.float32)
        kwargs: dict[str, Any] = {
            "language": self._config.language,
            "beam_size": self._config.beam_size,
            "vad_filter": False,
            "condition_on_previous_text": self._config.condition_on_previous_text,
            "no_speech_threshold": self._config.no_speech_threshold,
        }
        if self._config.initial_prompt:
            kwargs["initial_prompt"] = self._config.initial_prompt
        if self._config.hotwords:
            kwargs["hotwords"] = self._config.hotwords
        segments, info = self._model.transcribe(samples, **kwargs)
        parts = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
        raw_prob = getattr(info, "language_probability", None)
        return TranscriptionResult(
            text=" ".join(parts).strip(),
            language=getattr(info, "language", None),
            language_probability=float(raw_prob) if raw_prob is not None else None,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        """Return trimmed transcript text for a mono 16 kHz float32 array."""
        return self.transcribe_with_info(audio).text
