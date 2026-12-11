"""Offline speech-to-text using faster-whisper on CPU (int8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.config import SttConfig


@dataclass(frozen=True)
class TranscriptionResult:
    """Transcript text paired with Whisper language and confidence metadata."""

    text: str
    language: str | None
    language_probability: float | None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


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
        # Never send pure silence to Whisper, because initial_prompt can be echoed back.
        if float(np.max(np.abs(samples))) < 1e-4:
            return TranscriptionResult(text="", language=None, language_probability=None)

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
        segments_list = list(segments)
        parts = [seg.text.strip() for seg in segments_list if getattr(seg, "text", "").strip()]
        logprobs = [
            float(seg.avg_logprob)
            for seg in segments_list
            if getattr(seg, "avg_logprob", None) is not None
        ]
        no_speeches = [
            float(seg.no_speech_prob)
            for seg in segments_list
            if getattr(seg, "no_speech_prob", None) is not None
        ]
        raw_prob = getattr(info, "language_probability", None)
        return TranscriptionResult(
            text=" ".join(parts).strip(),
            language=getattr(info, "language", None),
            language_probability=float(raw_prob) if raw_prob is not None else None,
            avg_logprob=(sum(logprobs) / len(logprobs)) if logprobs else None,
            no_speech_prob=(sum(no_speeches) / len(no_speeches)) if no_speeches else None,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        """Return trimmed transcript text for a mono 16 kHz float32 array."""
        return self.transcribe_with_info(audio).text
