"""Tests for Piper TTS and pyttsx3 fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import sounddevice as sd

from core.audio import AudioDeviceSnapshot
from core.config import TtsConfig
from core.tts import PiperTTS, Pyttsx3TTS, create_tts


class _FakePyttsx3Engine:
    def __init__(self) -> None:
        self.props: dict[str, object] = {}
        self.spoken: list[str] = []

    def setProperty(self, name: str, value: object) -> None:
        self.props[name] = value

    def say(self, text: str) -> None:
        self.spoken.append(text)

    def runAndWait(self) -> None:
        pass


class _FakePiperConfig:
    sample_rate = 22050


class _FakePiperVoice:
    config = _FakePiperConfig()

    def synthesize_stream_raw(self, _text: str):
        yield np.array([100, -100, 200], dtype=np.int16).tobytes()


class _FakeAudioChunk:
    sample_rate = 22050
    audio_float_array = np.array([0.5, -0.5], dtype=np.float32)


class _FakeModernPiperVoice:
    config = _FakePiperConfig()

    def synthesize(self, _text: str):
        yield _FakeAudioChunk()


def _tts_config(model_path: Path) -> TtsConfig:
    return TtsConfig(
        engine="piper",
        fallback_engine="pyttsx3",
        piper_model_path=model_path,
        piper_config_path=model_path.with_suffix(".onnx.json"),
        pyttsx3_rate=175,
        pyttsx3_volume=0.9,
    )


def test_create_tts_falls_back_to_pyttsx3_when_piper_model_missing(tmp_path: Path) -> None:
    cfg = _tts_config(tmp_path / "missing.onnx")
    fake_engine = _FakePyttsx3Engine()

    with patch("core.tts.Pyttsx3TTS", return_value=Pyttsx3TTS(cfg, engine=fake_engine)):
        tts = create_tts(cfg)

    assert tts.name == "pyttsx3"
    tts.speak("Hello Swiby")
    assert fake_engine.spoken == ["Hello Swiby"]
    assert fake_engine.props["rate"] == 175
    assert fake_engine.props["volume"] == 0.9


def test_piper_tts_plays_in_memory_pcm(tmp_path: Path) -> None:
    cfg = _tts_config(tmp_path / "voice.onnx")
    tts = PiperTTS(cfg, output_device=None, voice=_FakePiperVoice())

    with patch("core.tts.sd.play") as mock_play, patch("core.tts.sd.wait") as mock_wait:
        tts.speak("Testing Piper")

    mock_play.assert_called_once()
    waveform = mock_play.call_args.args[0]
    assert np.array_equal(waveform, np.array([100, -100, 200], dtype=np.int16))
    assert mock_play.call_args.kwargs["samplerate"] == 22050
    mock_wait.assert_called_once()


def test_piper_tts_supports_modern_audio_chunk_synthesize(tmp_path: Path) -> None:
    cfg = _tts_config(tmp_path / "voice.onnx")
    tts = PiperTTS(cfg, output_device=None, voice=_FakeModernPiperVoice())

    with patch("core.tts.sd.play") as mock_play, patch("core.tts.sd.wait") as mock_wait:
        tts.speak("Modern Piper")

    mock_play.assert_called_once()
    waveform = mock_play.call_args.args[0]
    assert waveform.dtype == np.int16
    assert len(waveform) == 2
    assert mock_play.call_args.kwargs["samplerate"] == 22050
    mock_wait.assert_called_once()


def test_piper_tts_adapts_and_resamples_when_output_device_rejects_rate(tmp_path: Path) -> None:
    cfg = _tts_config(tmp_path / "voice.onnx")
    tts = PiperTTS(cfg, output_device=None, auto_adapt_devices=True, voice=_FakePiperVoice())
    rates_tried: list[int] = []

    def fake_play(_wav, samplerate, device=None):
        rates_tried.append(int(samplerate))
        if int(samplerate) == 22050:
            raise sd.PortAudioError("Invalid sample rate")

    snap = AudioDeviceSnapshot("BT", 16000.0, "BT Stereo", 48000.0)
    with patch("core.tts.sd.play", side_effect=fake_play), patch(
        "core.tts.sd.wait"
    ), patch("core.tts.get_default_devices", return_value=snap):
        tts.speak("Adaptive Piper")

    assert rates_tried == [22050, 22050, 48000]


def test_pyttsx3_refreshes_engine_when_default_output_changes(tmp_path: Path) -> None:
    cfg = _tts_config(tmp_path / "missing.onnx")
    eng1 = _FakePyttsx3Engine()
    eng2 = _FakePyttsx3Engine()

    snaps = iter(
        [
            AudioDeviceSnapshot("Mic", 16000.0, "Laptop Speakers", 44100.0),
            AudioDeviceSnapshot("Mic", 16000.0, "Bluetooth Earphones", 48000.0),
        ]
    )
    with patch("core.tts.get_default_devices", side_effect=lambda refresh=False: next(snaps)), patch(
        "core.tts.Pyttsx3TTS._build_engine", side_effect=[eng1, eng2]
    ):
        tts = Pyttsx3TTS(cfg, auto_adapt_devices=True)
        tts._custom_engine = False
        tts.speak("Switched to earphones")

    assert eng1.spoken == []
    assert eng2.spoken == ["Switched to earphones"]
