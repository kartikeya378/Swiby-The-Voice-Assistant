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


def test_stt_silence_never_calls_whisper_and_logs_segment_probs(tmp_path: Path) -> None:
    from core.audio import save_wav_pcm16
    from scripts.stt_benchmark import benchmark_models, format_benchmark_report

    @dataclass
    class _DetailedSeg:
        text: str
        avg_logprob: float
        no_speech_prob: float

    class _DetailedWhisper:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, _audio: np.ndarray, **_kwargs: object):
            self.calls += 1
            return (
                [
                    _DetailedSeg("Open YouTube", -0.20, 0.04),
                    _DetailedSeg("and search Python", -0.30, 0.06),
                ],
                _FakeInfo("en", 0.99),
            )

    model = _DetailedWhisper()
    cfg = _stt_config()
    stt = WhisperSTT(cfg, model=model)

    # Pure silence is blocked before reaching model.transcribe.
    silent_res = stt.transcribe_with_info(np.zeros(3200, dtype=np.float32))
    assert silent_res.text == ""
    assert model.calls == 0

    # Real speech records mean avg_logprob and no_speech_prob.
    res = stt.transcribe_with_info(np.full(3200, 0.25, dtype=np.float32))
    assert res.text == "Open YouTube and search Python"
    assert abs((res.avg_logprob or 0.0) - (-0.25)) < 1e-6
    assert abs((res.no_speech_prob or 0.0) - 0.05) < 1e-6

    # Benchmark compares multiple models side by side on saved WAV clip.
    wav_path = tmp_path / "sample.wav"
    save_wav_pcm16(wav_path, np.full(3200, 0.3, dtype=np.float32), 16000)

    def _factory(s_cfg: SttConfig) -> WhisperSTT:
        return WhisperSTT(s_cfg, model=_FakeWhisperModel([f"transcript-{s_cfg.model_size}"]))

    comparisons = benchmark_models([wav_path], cfg, models=("base", "small"), stt_factory=_factory)
    report = format_benchmark_report(comparisons, models=("base", "small"))
    assert "transcript-base" in report
    assert "transcript-small" in report
    assert "sample.wav" in report
