"""Tests for in-memory audio capture and buffer wiping."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
import wave

import numpy as np
import sounddevice as sd

from core.audio import (
    AudioCapture,
    AudioDeviceSnapshot,
    clear_audio_buffer,
    get_default_devices,
    normalize_audio,
    remove_low_freq_rumble,
    save_wav_pcm16,
    select_preferred_input_device,
)
from core.config import AudioConfig


def _make_audio_config() -> AudioConfig:
    return AudioConfig(
        sample_rate=16000,
        channels=1,
        dtype="float32",
        block_size=512,
        input_device=None,
        output_device=None,
        max_record_seconds=5.0,
    )


def test_clear_audio_buffer_zeroes_samples() -> None:
    buf = np.ones(512, dtype=np.float32) * 0.75
    clear_audio_buffer(buf)
    assert np.all(buf == 0.0)


def test_audio_capture_callback_enqueues_mono_chunk() -> None:
    capture = AudioCapture(_make_audio_config(), max_queue_chunks=4)
    indata = np.full((512, 1), 0.25, dtype=np.float32)

    capture._callback(indata, 512, None, 0)
    chunk = capture.read_chunk(timeout=0.1)

    assert chunk is not None
    assert chunk.shape == (512,)
    assert np.allclose(chunk, 0.25)


def test_save_wav_pcm16_writes_16khz_mono_wav(tmp_path: Path) -> None:
    out_path = tmp_path / "debug" / "last.wav"
    samples = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)

    save_wav_pcm16(out_path, samples, sample_rate=16000)

    assert out_path.is_file()
    with wave.open(str(out_path), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 16000
        assert wav_file.getnframes() == 4


def test_audio_capture_resamples_48khz_bluetooth_stream_to_16khz_512() -> None:
    capture = AudioCapture(_make_audio_config(), max_queue_chunks=8)
    capture._stream_sample_rate = 48000

    # 1536 frames at 48 kHz == 512 frames at 16 kHz
    indata = np.full((1536, 1), 0.3, dtype=np.float32)
    capture._callback(indata, 1536, None, 0)

    chunk = capture.read_chunk(timeout=0.1)
    assert chunk is not None
    assert chunk.shape == (512,)
    assert np.allclose(chunk, 0.3, atol=1e-4)


def test_audio_capture_start_falls_back_to_native_sample_rate_on_portaudio_error() -> None:
    capture = AudioCapture(_make_audio_config())
    fake_stream = MagicMock()
    call_rates: list[int] = []

    def fake_input_stream(**kwargs):
        call_rates.append(int(kwargs["samplerate"]))
        if int(kwargs["samplerate"]) == 16000:
            raise sd.PortAudioError("Invalid sample rate")
        return fake_stream

    snap = AudioDeviceSnapshot("BT Headset", 48000.0, "BT Headset", 48000.0)
    with patch("core.audio.sd.InputStream", side_effect=fake_input_stream), patch(
        "core.audio.get_default_devices", return_value=snap
    ), patch("core.audio.select_preferred_input_device", return_value=(None, None, None)):
        capture.start()

    assert call_rates == [16000, 16000, 48000]
    assert capture._stream_sample_rate == 48000
    capture.stop()


def test_get_default_devices_refresh_reinitializes_portaudio() -> None:
    with patch("core.audio.sd._terminate") as mock_term, patch(
        "core.audio.sd._initialize"
    ) as mock_init, patch(
        "core.audio.sd.query_devices",
        side_effect=[
            {"name": "Earbuds Mic", "default_samplerate": 16000.0},
            {"name": "Earbuds Audio", "default_samplerate": 48000.0},
        ],
    ):
        snap = get_default_devices(refresh=True)

    mock_term.assert_called_once()
    mock_init.assert_called_once()
    assert snap.input_name == "Earbuds Mic"
    assert snap.output_name == "Earbuds Audio"


def test_normalize_audio_boosts_quiet_speech_and_respects_max_gain() -> None:
    quiet = np.full(100, 0.05, dtype=np.float32)
    normalize_audio(quiet, target_peak=0.7, max_gain=6.0)
    # 0.05 * 6.0 = 0.30 (capped by max_gain=6.0)
    assert np.allclose(quiet, 0.30, atol=1e-5)

    loud = np.full(100, 0.9, dtype=np.float32)
    normalize_audio(loud, target_peak=0.7, max_gain=6.0)
    # Loud audio must never be attenuated.
    assert np.allclose(loud, 0.9, atol=1e-5)


def test_select_preferred_input_device_prefers_wasapi_headset_mic() -> None:
    cfg = _make_audio_config()
    hostapis = [
        {"name": "MME"},
        {"name": "Windows WASAPI"},
    ]
    devices = [
        {"name": "Microphone Array (Intel)", "hostapi": 1, "max_input_channels": 2, "default_samplerate": 48000.0},
        {"name": "Headset (OPPO Enco Buds2 Hands-Free)", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 16000.0},
        {"name": "Headset (OPPO Enco Buds2 Hands-Free)", "hostapi": 1, "max_input_channels": 1, "default_samplerate": 16000.0},
    ]
    with patch("core.audio.sd.query_devices", return_value=devices), patch(
        "core.audio.sd.query_hostapis", return_value=hostapis
    ):
        idx, name, sr = select_preferred_input_device(cfg)

    assert idx == 2
    assert name == "Headset (OPPO Enco Buds2 Hands-Free)"
    assert sr == 16000.0


def test_select_preferred_input_device_skips_stereo_mix_default_for_real_mic() -> None:
    cfg = _make_audio_config()
    hostapis = [
        {"name": "MME"},
        {"name": "Windows WASAPI"},
    ]
    devices = [
        {"name": "Stereo Mix (Realtek(R) Audio)", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
        {"name": "Microphone Array (Intel)", "hostapi": 1, "max_input_channels": 2, "default_samplerate": 48000.0},
    ]
    fake_default = MagicMock()
    fake_default.device = [0, 0]
    with patch("core.audio.sd.query_devices", return_value=devices), patch(
        "core.audio.sd.query_hostapis", return_value=hostapis
    ), patch("core.audio.sd.default", fake_default):
        idx, name, sr = select_preferred_input_device(cfg)

    assert idx == 1
    assert name == "Microphone Array (Intel)"
    assert sr == 48000.0


def test_remove_low_freq_rumble_cleans_dc_and_preserves_speech_and_flat_arrays() -> None:
    # Flat test buffers stay unchanged.
    flat = np.ones(1600, dtype=np.float32) * 0.5
    assert np.allclose(remove_low_freq_rumble(flat.copy()), 0.5)

    # DC offset + 25 Hz rumble is attenuated while 500 Hz speech tone passes cleanly.
    t = np.arange(3200, dtype=np.float32) / 16000.0
    speech = 0.05 * np.sin(2.0 * np.pi * 500.0 * t)
    rumble = 0.20 + 0.15 * np.sin(2.0 * np.pi * 25.0 * t)
    cleaned = remove_low_freq_rumble((speech + rumble).astype(np.float32), sample_rate=16000)
    # Speech peak stays near ~0.05-0.08 instead of ~0.35 rumble-dominated peak.
    assert float(np.max(np.abs(cleaned[300:-300]))) < 0.12
    assert float(np.mean(cleaned)) < 0.01
