"""Tests for YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import load_config


def test_load_default_settings() -> None:
    config_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    cfg = load_config(config_path)

    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.channels == 1
    assert cfg.audio.block_size == 512
    assert cfg.audio.auto_adapt_devices is True
    assert cfg.audio.device_check_interval_s == 3.0
    assert cfg.audio.pre_roll_seconds == 0.6
    assert cfg.audio.ring_buffer_seconds == 2.0
    assert cfg.audio.normalize_target_peak == 0.78
    assert cfg.audio.normalize_max_gain == 15.0
    assert cfg.vad.threshold == 0.22
    assert cfg.vad.min_speech_ms == 140
    assert cfg.vad.min_speech_peak == 0.012
    assert cfg.stt.model_size == "small"
    assert cfg.stt.compute_type == "int8"
    assert cfg.stt.device == "cpu"
    assert cfg.stt.language == "en"
    assert cfg.stt.beam_size == 5
    assert cfg.stt.condition_on_previous_text is False
    assert cfg.stt.no_speech_threshold == 0.5
    assert cfg.stt.initial_prompt is not None and "Swiby" in cfg.stt.initial_prompt
    assert cfg.stt.hotwords is not None and "Swiby" in cfg.stt.hotwords
    assert cfg.tts.engine == "piper"
    assert cfg.tts.fallback_engine == "pyttsx3"
    assert cfg.security.delete_audio_after_stt is True
    assert cfg.security.speaker_verification_enabled is True
    assert cfg.security.speaker_threshold == 0.20
    assert cfg.security.speaker_high_threshold == 0.35
    assert cfg.security.max_failed_verifications == 4
    assert cfg.security.lockout_cooldown_seconds == (30, 120, 600)
    assert cfg.security.keyring_master_key_username == "voiceprint_master_key"
    assert cfg.security.enrollment_phrases_count == 20
    assert cfg.security.min_enroll_peak == 0.03
    assert cfg.security.max_enroll_clip_peak == 0.99
    assert cfg.security.min_enroll_seconds == 0.5
    assert cfg.security.audit_log_path.name == "audit.jsonl"
    assert cfg.debug.save_last_wav is False
    assert cfg.debug.last_wav_path.name == "last.wav"
    assert cfg.nlu.vocabulary_path.name == "vocabulary.yaml"
    assert cfg.nlu.intents_path.name == "intents.yaml"
    assert cfg.nlu.rapidfuzz_threshold == 0.82
    assert cfg.nlu.semantic_threshold == 0.62
    assert cfg.nlu.low_confidence_threshold == 0.40
    assert cfg.nlu.wake_word_threshold == 78.0
    assert "bye" in cfg.nlu.exit_phrases
    assert "all set" in cfg.nlu.filler_words
    assert "now" in cfg.nlu.filler_words
    assert cfg.nlu.speak_on_exit is False
    assert cfg.nlu.followup_window_seconds == 8.0
    assert cfg.kb.db_path.name == "swiby.db"
    assert cfg.hotkey.push_to_talk == "<ctrl>+<alt>+s"
    assert cfg.hotkey.hard_mute == "<ctrl>+<alt>+m"
    assert cfg.wake.enabled is True
    assert cfg.wake.backend == "vad_stt"
    assert cfg.wake.engine == "vad_stt"
    assert cfg.wake.model_path == "models/wake/swiby.onnx"
    assert cfg.wake.threshold == 0.20
    assert cfg.wake.sensitivity == 0.5
    assert cfg.wake.cooldown_seconds == 2.0
    assert cfg.wake.pre_roll_seconds == 0.5
    assert cfg.system.allowlist_path.name == "allowlist.yaml"
    assert cfg.system.default_volume_step == 10
    assert cfg.system.default_brightness_step == 10
    assert cfg.productivity.default_timer_minutes == 5
    assert cfg.orchestrator.routines_path.name == "routines.yaml"
    assert cfg.orchestrator.max_context_turns == 10
    assert cfg.orchestrator.max_undo_entries == 10
    assert cfg.orchestrator.retry_on_verify_failure is True
    assert cfg.web.timeout_seconds == 10.0
    assert cfg.web.weather_ttl_seconds == 3600
    assert cfg.web.news_ttl_seconds == 1800
    assert cfg.web.wikipedia_ttl_seconds == 604800
    assert cfg.web.currency_ttl_seconds == 21600
    assert cfg.media.allowlist_path.name == "allowlist.yaml"
    assert cfg.media.resolver_provider == "yt_dlp"
    assert cfg.media.resolver_timeout_seconds == 10.0
    assert cfg.media.resolver_cache_ttl_seconds == 1800
    assert cfg.media.resolver_max_results == 5
    assert cfg.media.media_session_ttl_seconds == 600
    assert cfg.media.replace_previous_window is True
    assert cfg.media.single_playback is True
    assert cfg.media.close_untracked_matches is True
    assert cfg.media.window_track_timeout_seconds == 5.0
    assert cfg.media.window_close_wait_seconds == 2.0
    assert cfg.media.clarification_ttl_seconds == 30.0
    assert cfg.media.youtube_api_enabled is False


def test_load_config_rejects_invalid_block_size(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "settings.yaml"
    bad_yaml.write_text(
        """
audio:
  sample_rate: 16000
  channels: 1
  dtype: float32
  block_size: 1024
  max_record_seconds: 10.0
hotkey:
  push_to_talk: "<ctrl>+<alt>+s"
vad:
  threshold: 0.5
  min_speech_ms: 250
  min_silence_ms: 700
  speech_pad_ms: 200
  no_speech_timeout_s: 5.0
stt:
  model_size: base
  device: cpu
  compute_type: int8
  language: en
  beam_size: 1
tts:
  engine: piper
  fallback_engine: pyttsx3
  piper_model_path: models/piper/model.onnx
  piper_config_path: models/piper/model.onnx.json
  pyttsx3_rate: 175
  pyttsx3_volume: 1.0
security:
  delete_audio_after_stt: true
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="block_size"):
        load_config(bad_yaml)


def test_load_config_supports_openwakeword_and_validates_wake(tmp_path: Path) -> None:
    root_yaml = (Path(__file__).resolve().parent.parent / "config" / "settings.yaml").read_text(
        encoding="utf-8"
    )
    oww_yaml = tmp_path / "settings_oww.yaml"
    oww_yaml.write_text(
        root_yaml.replace('backend: "vad_stt"', 'backend: "openwakeword"'),
        encoding="utf-8",
    )
    cfg = load_config(oww_yaml)
    assert cfg.wake.backend == "openwakeword"
    assert cfg.wake.engine == "openwakeword"

    bad_thresh = tmp_path / "settings_bad_thresh.yaml"
    bad_thresh.write_text(root_yaml.replace("threshold: 0.20", "threshold: 1.5"), encoding="utf-8")
    with pytest.raises(ValueError, match="wake.threshold"):
        load_config(bad_thresh)

    bad_preroll = tmp_path / "settings_bad_preroll.yaml"
    bad_preroll.write_text(
        root_yaml.replace("pre_roll_seconds: 0.5", "pre_roll_seconds: -0.1"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pre_roll_seconds"):
        load_config(bad_preroll)
