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


def test_persistent_audio_capture_ring_buffer_preroll_and_5min_idle(caplog) -> None:
    from dataclasses import replace
    import logging
    from core.audio import AudioCapture, clear_audio_buffer

    class _FakeStream:
        def __init__(self, **_kwargs) -> None:
            self.active = True
            self.stopped = False
            self.closed = False

        def start(self) -> None:
            self.active = True

        def stop(self) -> None:
            self.stopped = True
            self.active = False

        def close(self) -> None:
            self.closed = True

    cfg = replace(
        _make_audio_config(),
        auto_adapt_devices=True,
        pre_roll_seconds=0.6,
        ring_buffer_seconds=2.0,
    )
    devices = [
        {"name": "Headset (CMF Buds Hands-Free)", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 16000.0},
    ]
    hostapis = [{"name": "Windows WASAPI"}]

    caplog.set_level(logging.DEBUG, logger="core.audio")
    with patch("core.audio.sd.InputStream", side_effect=lambda **kw: _FakeStream(**kw)), patch(
        "core.audio.sd.query_devices", return_value=devices
    ), patch("core.audio.sd.query_hostapis", return_value=hostapis):
        cap = AudioCapture(cfg)
        cap.start(reason="startup")
        assert cap.open_count == 1
        assert cap.reopen_count == 0

        # Push 2.5s of identifiable audio via callback into ring buffer + queue.
        for idx in range(78):
            chunk = np.full((512, 1), 0.01 * ((idx % 10) + 1), dtype=np.float32)
            cap._callback(chunk, 512, None, 0)  # type: ignore[arg-type]

        pre_roll = cap.get_pre_roll()
        assert pre_roll is not None
        assert pre_roll.size == int(round(0.6 * 16000))
        clear_audio_buffer(pre_roll)

        # Simulated 5-minute idle run (100 checks at 3s intervals) without device changes:
        # stream stays open and open_count remains exactly 1.
        for _ in range(100):
            assert cap.check_device_change() is None
        assert cap.open_count == 1
        assert cap.reopen_count == 0
        assert "open_count=1" in caplog.text

        # Drain queue without closing stream.
        drained = cap.drain_pending(clear_ring=False)
        assert drained > 0
        assert cap.is_open is True
        assert cap.open_count == 1

        # Device change triggers reopen with a logged reason.
        devices[0]["name"] = "Microphone Array (Intel)"
        reason = cap.check_device_change()
        assert reason is not None and "preferred_device_changed" in reason
        cap.reopen(reason)
        assert cap.reopen_count == 1
        assert cap.open_count == 2
        cap.stop()
        assert cap.is_open is False


def test_audio_check_clipping_estimate_and_temp_cleanup(tmp_path: Path) -> None:
    from scripts.audio_check import analyze_clip, run_audio_check

    # 200ms silence pre-roll followed by speech looks clean ("ok").
    clean = np.concatenate(
        [np.zeros(3200, dtype=np.float32), np.full(12800, 0.25, dtype=np.float32)]
    )
    m_clean = analyze_clip(clean, 16000)
    assert m_clean.first_100ms_rms == 0.0
    assert m_clean.start_clip_estimate.startswith("ok") or "low_preroll_energy" in m_clean.start_clip_estimate

    # Full-energy speech already slamming sample 0 flags possible start clipping.
    abrupt = np.full(8000, 0.35, dtype=np.float32)
    m_abrupt = analyze_clip(abrupt, 16000)
    assert "possible_start_clipping" in m_abrupt.start_clip_estimate

    # Verify temporary debug WAVs are removed unless keep=True.
    settings_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    debug_dir = tmp_path / "debug"
    with patch("scripts.audio_check.AudioCapture") as fake_cap_cls, patch(
        "scripts.audio_check.SileroVAD"
    ) as fake_vad_cls:
        fake_cap = fake_cap_cls.return_value
        fake_cap.active_device_name = "Test Mic"
        fake_cap.active_sample_rate = 16000
        fake_cap.open_count = 1
        fake_cap.reopen_count = 0
        fake_cap.get_pre_roll.return_value = None
        fake_vad_cls.return_value.record_utterance.return_value = np.full(1600, 0.2, dtype=np.float32)

        metrics = run_audio_check(
            settings_path,
            count=2,
            keep=False,
            debug_dir=debug_dir,
            input_fn=lambda _p: "",
        )
        assert len(metrics) == 2
        assert list(debug_dir.glob("*.wav")) == []

        run_audio_check(
            settings_path,
            count=1,
            keep=True,
            debug_dir=debug_dir,
            input_fn=lambda _p: "",
        )
        assert len(list(debug_dir.glob("*.wav"))) == 1
