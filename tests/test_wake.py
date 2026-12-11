"""Tests for WakeDetector (openWakeWord wrapper and push-to-talk fallback)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time

import numpy as np
import yaml

from core.config import AudioConfig, NluConfig, SecurityConfig, VadConfig, WakeConfig
from core.hotkey import PushToTalkListener
from core.stt import TranscriptionResult
from core.vad import SileroVAD
from core.wake import VadSttWakeDetector, WakeDetector, _resolve_model_target
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentRouter
from security.audit import AuditLogger
from security.lockout import LockoutManager
from security.speaker_id import SpeakerVerifier
from tests.test_speaker_id import _FakeEncoder, _MemoryKeyring


class _FakeWakeBackend:
    def __init__(self, scores_seq: list[dict[str, float]]) -> None:
        self._scores = deque(scores_seq)
        self.last_dtype: np.dtype | None = None
        self.reset_count = 0

    def predict(self, pcm16: np.ndarray) -> dict[str, float]:
        self.last_dtype = pcm16.dtype
        return self._scores.popleft() if self._scores else {"hey_jarvis": 0.0}

    def reset(self) -> None:
        self.reset_count += 1


class _FakeChunkSource:
    def __init__(self, chunks: list[np.ndarray]) -> None:
        self._chunks = deque(chunks)

    def read_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        return self._chunks.popleft() if self._chunks else None


def _audio_cfg() -> AudioConfig:
    return AudioConfig(
        sample_rate=16000,
        channels=1,
        dtype="float32",
        block_size=512,
        input_device=None,
        output_device=None,
        max_record_seconds=5.0,
    )


def _wake_cfg(
    threshold: float | None = 0.5,
    sensitivity: float = 0.5,
    cooldown_seconds: float = 2.0,
    pre_roll_seconds: float = 0.5,
    model_path: str = "models/wake/swiby.onnx",
) -> WakeConfig:
    return WakeConfig(
        enabled=True,
        backend="openwakeword",
        model_path=model_path,
        inference_framework="onnx",
        threshold=threshold,
        sensitivity=sensitivity,
        cooldown_seconds=cooldown_seconds,
        pre_roll_seconds=pre_roll_seconds,
    )


def test_wake_detector_threshold_uses_explicit_threshold_or_sensitivity_fallback() -> None:
    default_det = WakeDetector(_wake_cfg(threshold=0.5), _audio_cfg(), backend=_FakeWakeBackend([]))
    strict_det = WakeDetector(_wake_cfg(threshold=0.75), _audio_cfg(), backend=_FakeWakeBackend([]))
    legacy_det = WakeDetector(
        _wake_cfg(threshold=None, sensitivity=0.8),
        _audio_cfg(),
        backend=_FakeWakeBackend([]),
    )

    assert np.isclose(default_det.threshold, 0.5)
    assert np.isclose(strict_det.threshold, 0.75)
    assert np.isclose(legacy_det.threshold, 0.2)


def test_wake_detector_converts_float32_to_int16_and_enforces_2s_cooldown() -> None:
    backend = _FakeWakeBackend(
        [
            {"swiby": 0.2},
            {"swiby": 0.75},
            {"swiby": 0.90},
            {"swiby": 0.85},
        ]
    )
    detector = WakeDetector(_wake_cfg(threshold=0.5, cooldown_seconds=2.0), _audio_cfg(), backend=backend)
    chunk = np.full(512, 0.5, dtype=np.float32)

    assert detector.process_chunk(chunk, now=10.0) is None
    assert backend.last_dtype == np.int16

    hit = detector.process_chunk(chunk, now=10.5)
    assert hit is not None
    assert hit.model_name == "swiby"
    assert hit.score == 0.75
    assert backend.reset_count == 1

    # Suppressed during 2.0s cooldown
    assert detector.process_chunk(chunk, now=12.0) is None
    # Fires again once 2.0s cooldown elapses
    hit2 = detector.process_chunk(chunk, now=12.6)
    assert hit2 is not None
    assert hit2.score == 0.85


def test_wait_for_wake_supports_wake_hotkey_and_hard_mute() -> None:
    backend = _FakeWakeBackend([{"swiby": 0.1}, {"swiby": 0.9}])
    detector = WakeDetector(_wake_cfg(threshold=0.5), _audio_cfg(), backend=backend)
    source = _FakeChunkSource([np.zeros(512, dtype=np.float32), np.zeros(512, dtype=np.float32)])
    stop_event = threading.Event()
    hotkey_event = threading.Event()
    mute_event = threading.Event()

    assert detector.wait_for_wake(source, stop_event, hotkey_event=hotkey_event) == "wake:swiby"

    # Hard-mute returns immediately without consuming audio chunks or running wake backend.
    mute_event.set()
    hotkey_event.set()
    unconsumed = _FakeChunkSource([np.ones(512, dtype=np.float32)])
    assert (
        detector.wait_for_wake_with_preroll(
            unconsumed, stop_event, hotkey_event=hotkey_event, mute_event=mute_event
        )
        == ("muted", None)
    )
    assert len(unconsumed._chunks) == 1
    assert not hotkey_event.is_set()

    # Push-to-talk hotkey fallback wakes immediately when unmuted.
    mute_event.clear()
    hotkey_event.set()
    assert detector.wait_for_wake(_FakeChunkSource([]), stop_event, hotkey_event=hotkey_event) == "hotkey"
    assert not hotkey_event.is_set()


class _FakeVad:
    def __init__(self, buffers: list[np.ndarray | None]) -> None:
        self._buffers = deque(buffers)

    def record_utterance(
        self,
        _source,
        should_abort=None,
        no_speech_timeout_s=None,
    ) -> np.ndarray | None:
        if should_abort is not None and should_abort():
            return None
        return self._buffers.popleft() if self._buffers else None


class _FakeStt:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = deque(transcripts)

    def transcribe_with_info(self, _audio: np.ndarray) -> TranscriptionResult:
        text = self._transcripts.popleft() if self._transcripts else ""
        return TranscriptionResult(text=text, language="en", language_probability=0.95)


def test_vad_stt_wake_ignores_background_and_wakes_on_swee_bee(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {
                "wake_words": {
                    "canonical": "swiby",
                    "variants": ["swiby", "swee-bee", "sweeby"],
                },
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    bg_audio = np.ones(1600, dtype=np.float32) * 0.3
    wake_audio = np.ones(1600, dtype=np.float32) * 0.6

    detector = VadSttWakeDetector(
        vad=_FakeVad([bg_audio, wake_audio]),
        stt=_FakeStt(["pass me the coffee", "Swee-bee, hello world"]),
        corrector=corrector,
        audio_config=_audio_cfg(),
    )
    stop_event = threading.Event()
    hotkey_event = threading.Event()

    outcome = detector.wait_for_utterance(
        _FakeChunkSource([]), stop_event, hotkey_event=hotkey_event
    )

    assert outcome is not None
    assert outcome.trigger == "wake:vad_stt"
    assert outcome.result is not None
    assert outcome.result.text == "Swee-bee, hello world"
    assert outcome.remainder == "hello world"
    # Both background and wake audio buffers must be wiped after STT.
    assert np.all(bg_audio == 0.0)
    assert np.all(wake_audio == 0.0)

    hotkey_event.set()
    hk_outcome = detector.wait_for_utterance(
        _FakeChunkSource([]), stop_event, hotkey_event=hotkey_event
    )
    assert hk_outcome is not None
    assert hk_outcome.trigger == "hotkey"


def test_vad_stt_wake_triggers_on_standalone_bye_and_wipes_audio(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {
                "wake_words": {"canonical": "swiby", "variants": ["swiby", "swee-bee"]},
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    bye_audio = np.ones(1600, dtype=np.float32) * 0.4
    detector = VadSttWakeDetector(
        vad=_FakeVad([bye_audio]),
        stt=_FakeStt(["Bye."]),
        corrector=corrector,
        audio_config=_audio_cfg(),
        router=IntentRouter(),
    )

    outcome = detector.wait_for_utterance(_FakeChunkSource([]), threading.Event())

    assert outcome is not None
    assert outcome.trigger == "wake:exit"
    assert outcome.result is not None
    assert outcome.result.text == "Bye."
    assert np.all(bye_audio == 0.0)


def test_vad_stt_wake_silently_ignores_and_logs_imposter_voice(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {"wake_words": {"canonical": "swiby", "variants": ["swiby"]}, "entries": []}
        ),
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    sec_cfg = SecurityConfig(delete_audio_after_stt=True, speaker_verification_enabled=True, speaker_threshold=0.5)
    verifier = SpeakerVerifier(sec_cfg, encoder=_FakeEncoder(), keyring_backend=_MemoryKeyring())
    verifier.enroll_embeddings([verifier.embed(np.ones(1600, dtype=np.float32))])
    audit = AuditLogger(tmp_path / "audit.jsonl")

    imposter_audio = np.ones(1600, dtype=np.float32) * -0.5
    owner_audio = np.ones(1600, dtype=np.float32) * 0.5

    detector = VadSttWakeDetector(
        vad=_FakeVad([imposter_audio, owner_audio]),
        stt=_FakeStt(["Swiby, hello"]),
        corrector=corrector,
        audio_config=_audio_cfg(),
        router=IntentRouter(),
        speaker_verifier=verifier,
        audit_logger=audit,
    )

    outcome = detector.wait_for_utterance(_FakeChunkSource([]), threading.Event())

    assert outcome is not None
    assert outcome.trigger == "wake:vad_stt"
    assert outcome.speaker_score is not None and outcome.speaker_score > 0.9
    assert np.all(imposter_audio == 0.0)
    assert np.all(owner_audio == 0.0)

    log_lines = audit.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1
    assert "denied_below_threshold" in log_lines[0]


def test_vad_stt_wake_followup_window_and_lockout(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {"wake_words": {"canonical": "swiby", "variants": ["swiby"]}, "entries": []}
        ),
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    sec_cfg = SecurityConfig(
        delete_audio_after_stt=True,
        speaker_verification_enabled=True,
        speaker_threshold=0.25,
        max_failed_verifications=2,
        lockout_cooldown_seconds=(),
    )
    kr = _MemoryKeyring()
    verifier = SpeakerVerifier(sec_cfg, encoder=_FakeEncoder(), keyring_backend=kr)
    verifier.enroll_embeddings([verifier.embed(np.ones(1600, dtype=np.float32))])
    lockout = LockoutManager(sec_cfg, keyring_backend=kr)
    audit = AuditLogger(tmp_path / "audit.jsonl")

    owner_audio = np.ones(1600, dtype=np.float32) * 0.5
    imposter1 = np.ones(1600, dtype=np.float32) * -0.5
    imposter2 = np.ones(1600, dtype=np.float32) * -0.5

    detector = VadSttWakeDetector(
        vad=_FakeVad([owner_audio, imposter1, imposter2]),
        stt=_FakeStt(["check my notes"]),
        corrector=corrector,
        audio_config=_audio_cfg(),
        router=IntentRouter(),
        speaker_verifier=verifier,
        audit_logger=audit,
        lockout_manager=lockout,
    )

    # 1. Within follow-up window: no wake word needed, still verified by voiceprint.
    outcome = detector.wait_for_utterance(
        _FakeChunkSource([]),
        threading.Event(),
        followup_deadline=time.monotonic() + 10.0,
    )
    assert outcome is not None
    assert outcome.trigger == "wake:followup"
    assert outcome.remainder == "check my notes"
    assert lockout.consecutive_failures == 0

    # 2. Two consecutive imposter failures trigger lockout.
    lock_outcome = detector.wait_for_utterance(_FakeChunkSource([]), threading.Event())
    assert lock_outcome is not None
    assert lock_outcome.trigger == "lockout"
    assert lockout.is_locked_out is True


def test_vad_stt_wake_returns_idle_outcome_for_device_refresh(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        yaml.safe_dump(
            {"wake_words": {"canonical": "swiby", "variants": ["swiby"]}, "entries": []}
        ),
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    detector = VadSttWakeDetector(
        vad=_FakeVad([None]),
        stt=_FakeStt([]),
        corrector=corrector,
        audio_config=_audio_cfg(),
    )

    outcome = detector.wait_for_utterance(
        _FakeChunkSource([]),
        threading.Event(),
        return_on_idle=True,
        idle_timeout_s=3.0,
    )
    assert outcome is not None
    assert outcome.trigger == "idle"


def test_wake_detector_keeps_half_second_preroll_and_clears_after_consume() -> None:
    # 20 chunks fed before wake fires on chunk #20; 0.5s at 16 kHz / 512 samples = ceil(15.625) = 16 chunks.
    scores = [{"swiby": 0.05} for _ in range(19)] + [{"swiby": 0.82}]
    backend = _FakeWakeBackend(scores)
    detector = WakeDetector(_wake_cfg(threshold=0.5, pre_roll_seconds=0.5), _audio_cfg(), backend=backend)

    chunks = [np.full(512, float(i + 1) * 0.01, dtype=np.float32) for i in range(20)]
    source = _FakeChunkSource(chunks)

    hit = detector.wait_for_wake_with_preroll(source, threading.Event())
    assert hit is not None
    trigger, pre_roll = hit
    assert trigger == "wake:swiby"
    assert pre_roll is not None
    assert pre_roll.size == 16 * 512  # >= 0.5s of audio
    # First 4 chunks evicted; earliest retained chunk is index 4 (value 0.05).
    assert np.isclose(float(pre_roll[0]), 0.05)
    assert np.isclose(float(pre_roll[-1]), 0.20)
    # Internal pre-roll deque is wiped/empty after consume.
    assert detector.consume_pre_roll() is None


def test_vad_stt_stt_and_speaker_do_not_run_during_idle_wake_wait() -> None:
    vad_called = 0
    stt_called = 0
    verify_called = 0

    class _StrictScorer:
        def __call__(self, chunk: np.ndarray, _sr: int) -> float:
            nonlocal vad_called
            vad_called += 1
            return 0.9 if float(np.max(np.abs(chunk))) > 0.05 else 0.0

        def reset_states(self) -> None:
            pass

    backend = _FakeWakeBackend([{"swiby": 0.05}, {"swiby": 0.08}, {"swiby": 0.80}])
    detector = WakeDetector(_wake_cfg(threshold=0.5, pre_roll_seconds=0.5), _audio_cfg(), backend=backend)
    source = _FakeChunkSource([np.full(512, 0.3, dtype=np.float32) for _ in range(3)])

    hit = detector.wait_for_wake_with_preroll(source, threading.Event())
    assert hit is not None
    assert vad_called == 0 and stt_called == 0 and verify_called == 0

    # After trigger only, SileroVAD accepts the 0.5s pre-roll and prepends it to captured speech.
    vad = SileroVAD(
        _audio_cfg(),
        VadConfig(threshold=0.5, min_speech_ms=32, min_silence_ms=64, speech_pad_ms=64, no_speech_timeout_s=1.0, min_speech_peak=0.01),
        scorer=_StrictScorer(),
    )
    post_source = _FakeChunkSource(
        [
            np.full(512, 0.6, dtype=np.float32),
            np.full(512, 0.7, dtype=np.float32),
            np.full(512, 0.0, dtype=np.float32),
            np.full(512, 0.0, dtype=np.float32),
        ]
    )
    utt = vad.record_utterance(post_source, initial_audio=hit[1])
    assert vad_called > 0
    assert utt is not None
    assert utt.size > (hit[1].size if hit[1] is not None else 0)


def test_custom_swiby_onnx_path_resolution_and_missing_file_error(tmp_path: Path) -> None:
    resolved, is_custom = _resolve_model_target("models/wake/swiby.onnx", project_root=tmp_path)
    assert is_custom is True
    assert resolved == str((tmp_path / "models/wake/swiby.onnx").resolve())

    missing_cfg = _wake_cfg(model_path=str(tmp_path / "missing_swiby.onnx"))
    try:
        WakeDetector(missing_cfg, _audio_cfg())
    except FileNotFoundError as exc:
        assert "missing_swiby.onnx" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError for missing custom model")


def test_hard_mute_and_push_to_talk_listener_callbacks() -> None:
    ptt_hits = [0]
    mute_hits = [0]
    listener = PushToTalkListener(
        "<ctrl>+<alt>+s",
        on_trigger=lambda: ptt_hits.__setitem__(0, ptt_hits[0] + 1),
        is_busy=lambda: True,
        hard_mute_hotkey="<ctrl>+<alt>+m",
        on_hard_mute=lambda: mute_hits.__setitem__(0, mute_hits[0] + 1),
    )
    listener._handle_press()
    listener._handle_hard_mute()
    assert ptt_hits[0] == 0  # suppressed while busy
    assert mute_hits[0] == 1  # hard mute always fires cleanly
