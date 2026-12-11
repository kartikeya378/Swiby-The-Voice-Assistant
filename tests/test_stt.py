"""Tests for faster-whisper STT wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.config import SttConfig
from core.stt import WhisperSTT


@dataclass
class _FakeSegment:
    text: str


@dataclass
class _FakeInfo:
    language: str
    language_probability: float


class _FakeWhisperModel:
    def __init__(self, texts: list[str]) -> None:
        self._texts = texts
        self.last_audio: np.ndarray | None = None
        self.last_kwargs: dict[str, object] = {}

    def transcribe(
        self, audio: np.ndarray, **kwargs: object
    ) -> tuple[list[_FakeSegment], _FakeInfo]:
        self.last_audio = audio
        self.last_kwargs = kwargs
        return [_FakeSegment(text=t) for t in self._texts], _FakeInfo("en", 0.98)


def _stt_config() -> SttConfig:
    return SttConfig(
        model_size="base",
        device="cpu",
        compute_type="int8",
        language="en",
        beam_size=1,
    )


def test_stt_joins_segments_and_passes_float32_array() -> None:
    fake_model = _FakeWhisperModel([" Hello ", " Swiby. "])
    stt = WhisperSTT(_stt_config(), model=fake_model)

    audio = np.ones(1600, dtype=np.float32)
    result = stt.transcribe(audio)

    assert result == "Hello Swiby."
    assert fake_model.last_audio is not None
    assert fake_model.last_audio.dtype == np.float32
    assert fake_model.last_kwargs["vad_filter"] is False


def test_stt_empty_audio_returns_empty_string() -> None:
    fake_model = _FakeWhisperModel(["ignored"])
    stt = WhisperSTT(_stt_config(), model=fake_model)

    assert stt.transcribe(np.array([], dtype=np.float32)) == ""
    assert fake_model.last_audio is None


def test_stt_transcribe_with_info_returns_language_metadata() -> None:
    fake_model = _FakeWhisperModel(["Test", "metadata"])
    stt = WhisperSTT(_stt_config(), model=fake_model)

    result = stt.transcribe_with_info(np.ones(800, dtype=np.float32))

    assert result.text == "Test metadata"
    assert result.language == "en"
    assert result.language_probability == 0.98


def test_stt_passes_hotwords_initial_prompt_and_anti_hallucination_flags() -> None:
    cfg = SttConfig(
        model_size="base",
        device="cpu",
        compute_type="int8",
        language="en",
        beam_size=5,
        initial_prompt="Swiby, Swee-bee, Dooby",
        hotwords="Swiby Swee-bee Dooby",
        condition_on_previous_text=False,
        no_speech_threshold=0.5,
    )
    fake_model = _FakeWhisperModel(["Dooby open notepad"])
    stt = WhisperSTT(cfg, model=fake_model)

    out = stt.transcribe(np.ones(800, dtype=np.float32))
    assert out == "Dooby open notepad"
    assert fake_model.last_kwargs["beam_size"] == 5
    assert fake_model.last_kwargs["initial_prompt"] == "Swiby, Swee-bee, Dooby"
    assert fake_model.last_kwargs["hotwords"] == "Swiby Swee-bee Dooby"
    assert fake_model.last_kwargs["condition_on_previous_text"] is False
    assert fake_model.last_kwargs["no_speech_threshold"] == 0.5
