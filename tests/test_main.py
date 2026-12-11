"""Tests for main.run_once pipeline and raw audio cleanup."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
from unittest.mock import patch

import numpy as np

from core.config import NluConfig, SecurityConfig, load_config
from core.stt import TranscriptionResult
from core.wake import WakeOutcome
from kb.store import KnowledgeBase
from main import (
    SessionState,
    _create_wake_detector,
    capture_post_wake_audio,
    handle_lockout,
    handle_openwakeword_wake,
    handle_vad_stt_wake,
    run_once,
)
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentRouter
from security.audit import AuditLogger
from security.lockout import LockoutManager
from security.speaker_id import SpeakerVerifier
from tests.test_speaker_id import _FakeEncoder, _MemoryKeyring


class _DummyCapture:
    def __init__(self, _audio_cfg) -> None:
        pass

    def __enter__(self) -> _DummyCapture:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        pass


class _DummyVad:
    def __init__(self, buffer: np.ndarray | None) -> None:
        self._buffer = buffer

    def record_utterance(self, _capture) -> np.ndarray | None:
        return self._buffer


class _DummyStt:
    def __init__(self, transcript: str) -> None:
        self._transcript = transcript
        self.saw_nonzero = False

    def transcribe_with_info(self, audio: np.ndarray) -> TranscriptionResult:
        self.saw_nonzero = bool(np.any(audio != 0.0))
        return TranscriptionResult(
            text=self._transcript,
            language="en",
            language_probability=0.95,
        )


class _DummyTts:
    name = "dummy"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str) -> None:
        self.spoken.append(text)


def test_run_once_transcribes_speaks_and_zeroes_audio(capsys, tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    wav_path = tmp_path / "debug" / "last.wav"
    cfg = replace(base_cfg, debug=replace(base_cfg.debug, save_last_wav=True, last_wav_path=wav_path))
    raw_audio = np.ones(1600, dtype=np.float32) * 0.5
    vad = _DummyVad(raw_audio)
    stt = _DummyStt("hello swiby")
    tts = _DummyTts()

    with patch("main.AudioCapture", _DummyCapture):
        result = run_once(cfg, vad, stt, tts)

    captured = capsys.readouterr().out
    assert result == "hello swiby"
    assert stt.saw_nonzero is True
    assert tts.spoken == ["hello swiby"]
    assert wav_path.is_file()
    assert "duration=0.10s, peak=0.7800" in captured
    assert "Language: en (prob=95.00%)" in captured
    assert "Transcript: hello swiby" in captured
    # Buffer must be wiped after transcription.
    assert np.all(raw_audio == 0.0)


def test_run_once_skips_wav_when_debug_disabled(tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    wav_path = tmp_path / "debug" / "last.wav"
    cfg = replace(base_cfg, debug=replace(base_cfg.debug, save_last_wav=False, last_wav_path=wav_path))
    raw_audio = np.ones(1600, dtype=np.float32) * 0.25

    with patch("main.AudioCapture", _DummyCapture):
        run_once(cfg, _DummyVad(raw_audio), _DummyStt("ok"), _DummyTts())

    assert not wav_path.exists()
    assert np.all(raw_audio == 0.0)


def test_run_once_logs_unmatched_and_handles_vocab_learning_commands(tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby, sweeby, swivy, sweaty]\nentries: []\n",
        encoding="utf-8",
    )
    cfg = replace(
        base_cfg,
        debug=replace(base_cfg.debug, save_last_wav=False),
        nlu=NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        ),
    )
    corrector = VocabularyCorrector(cfg.nlu)
    router = IntentRouter()
    state = SessionState()
    tts = _DummyTts()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        with patch("main.AudioCapture", _DummyCapture):
            # 1. Unmatched transcript with wake word is stripped, logged to KB, and echoed.
            r1 = run_once(
                cfg,
                _DummyVad(np.ones(800, dtype=np.float32) * 0.2),
                _DummyStt("Sweeby, open spot if i."),
                tts,
                corrector=corrector,
                router=router,
                kb=kb,
                state=state,
            )
            assert r1 == "open spot if i."
            unmatched = kb.list_unmatched()
            assert len(unmatched) == 1
            assert unmatched[0].raw_transcript == "Sweeby, open spot if i."

            # 2. Correction command saves previous raw (wake-stripped) transcript as alias.
            r2 = run_once(
                cfg,
                _DummyVad(np.ones(800, dtype=np.float32) * 0.2),
                _DummyStt("That was wrong, I said open spotify."),
                tts,
                corrector=corrector,
                router=router,
                kb=kb,
                state=state,
            )
            assert "open spotify" in r2

            # 3. Spelling command learns a new word.
            r3 = run_once(
                cfg,
                _DummyVad(np.ones(800, dtype=np.float32) * 0.2),
                _DummyStt("Swiby, learn a new word, spell it s w i b y."),
                tts,
                corrector=corrector,
                router=router,
                kb=kb,
                state=state,
            )
            assert r3 == "Learned new word: swiby."

    assert corrector.correct("open spot if i") == "open spotify"


def test_create_wake_detector_falls_back_to_push_to_talk_when_disabled_or_broken() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    base_cfg = load_config(cfg_path)

    disabled_cfg = replace(base_cfg, wake=replace(base_cfg.wake, enabled=False))
    assert _create_wake_detector(disabled_cfg, cfg_path) is None

    oww_cfg = replace(base_cfg, wake=replace(base_cfg.wake, backend="openwakeword"))
    with patch("main.WakeDetector", side_effect=RuntimeError("model load failed")):
        assert _create_wake_detector(oww_cfg, cfg_path) is None


def test_post_wake_capture_runs_vad_only_after_wake_and_clears_preroll() -> None:
    vad_calls: list[np.ndarray | None] = []

    class _FakePostVad:
        def record_utterance(
            self,
            _source: object,
            should_abort=None,
            no_speech_timeout_s=None,
            initial_audio: np.ndarray | None = None,
        ) -> np.ndarray | None:
            _ = should_abort, no_speech_timeout_s
            vad_calls.append(None if initial_audio is None else initial_audio.copy())
            return np.ones(1024, dtype=np.float32) * 0.3

    pre_roll = np.full(8192, 0.25, dtype=np.float32)
    out = capture_post_wake_audio(_FakePostVad(), object(), "wake:swiby", pre_roll)  # type: ignore[arg-type]
    assert out is not None and out.size == 1024
    assert len(vad_calls) == 1 and vad_calls[0] is not None and vad_calls[0].size == 8192
    # Caller's pre-roll buffer is wiped in-place after capture.
    assert float(np.max(np.abs(pre_roll))) == 0.0

    # Hotkey ignores pre-roll.
    hk_roll = np.full(512, 0.4, dtype=np.float32)
    capture_post_wake_audio(_FakePostVad(), object(), "hotkey", hk_roll)  # type: ignore[arg-type]
    assert vad_calls[-1] is None


def test_openwakeword_wake_only_prompts_yes_without_logging_unmatched(tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby, swee-bee]\nentries: []\n",
        encoding="utf-8",
    )
    cfg = replace(
        base_cfg,
        debug=replace(base_cfg.debug, save_last_wav=False),
        nlu=NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        ),
    )
    corrector = VocabularyCorrector(cfg.nlu)
    router = IntentRouter()
    state = SessionState()
    tts = _DummyTts()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        seq_transcripts = iter(["Swee-bee.", "check status"])

        class _SeqStt:
            def transcribe_with_info(self, _audio: np.ndarray) -> TranscriptionResult:
                return TranscriptionResult(next(seq_transcripts), "en", 0.99)

        with patch("main.AudioCapture", _DummyCapture):
            # Case A: Audio captured only "Swee-bee." -> says "Yes?" and listens via run_once.
            resp = handle_openwakeword_wake(
                cfg,
                "wake:swiby",
                np.ones(800, dtype=np.float32) * 0.2,
                _DummyVad(np.ones(800, dtype=np.float32) * 0.2),
                _SeqStt(),  # type: ignore[arg-type]
                tts,
                corrector,
                router,
                kb,
                state,
            )
            assert resp == "check status"
            assert tts.spoken == ["Yes?", "check status"]
            unmatched = [r.raw_transcript for r in kb.list_unmatched()]
            assert "Swee-bee." not in unmatched

        tts2 = _DummyTts()
        with patch("main.AudioCapture", _DummyCapture):
            # Case B: No immediate post-wake speech (audio=None) -> prompts "Yes?" and captures command.
            resp2 = handle_openwakeword_wake(
                cfg,
                "wake:swiby",
                None,
                _DummyVad(np.ones(800, dtype=np.float32) * 0.2),
                _DummyStt("check status"),
                tts2,
                corrector,
                router,
                kb,
                state,
            )
            assert resp2 == "check status"
            assert tts2.spoken == ["Yes?", "check status"]


def test_handle_vad_stt_wake_runs_command_or_prompts_when_wake_only(tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby, swee-bee]\nentries: []\n",
        encoding="utf-8",
    )
    cfg = replace(
        base_cfg,
        debug=replace(base_cfg.debug, save_last_wav=False),
        nlu=NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        ),
    )
    corrector = VocabularyCorrector(cfg.nlu)
    router = IntentRouter()
    state = SessionState()
    tts = _DummyTts()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        # Case 1: Command included after wake word ("Swee-bee, hello").
        resp = handle_vad_stt_wake(
            cfg,
            WakeOutcome(
                trigger="wake:vad_stt",
                result=TranscriptionResult("Swee-bee, hello", "en", 0.99),
                remainder="hello",
                duration_s=0.5,
                peak_amp=0.4,
            ),
            _DummyVad(None),
            _DummyStt(""),
            tts,
            corrector,
            router,
            kb,
            state,
        )
        assert resp == "hello"

        # Case 2: Only wake word spoken ("Swiby") -> says "Yes?" and records follow-up.
        with patch("main.AudioCapture", _DummyCapture):
            resp2 = handle_vad_stt_wake(
                cfg,
                WakeOutcome(
                    trigger="wake:vad_stt",
                    result=TranscriptionResult("Swiby", "en", 0.99),
                    remainder="",
                    duration_s=0.3,
                    peak_amp=0.3,
                ),
                _DummyVad(np.ones(800, dtype=np.float32) * 0.2),
                _DummyStt("check status"),
                tts,
                corrector,
                router,
                kb,
                state,
            )
        assert resp2 == "check status"
        assert tts.spoken == ["hello", "Yes?", "check status"]


def test_bye_sets_stop_event_immediately_without_logging_unmatched(tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby, swee-bee]\nentries: []\n",
        encoding="utf-8",
    )
    cfg = replace(
        base_cfg,
        debug=replace(base_cfg.debug, save_last_wav=False),
        nlu=NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
            speak_on_exit=False,
        ),
    )
    corrector = VocabularyCorrector(cfg.nlu)
    router = IntentRouter()
    state = SessionState()
    tts = _DummyTts()
    stop_event = threading.Event()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        resp = handle_vad_stt_wake(
            cfg,
            WakeOutcome(
                trigger="wake:exit",
                result=TranscriptionResult("Bye.", "en", 0.99),
                remainder="Bye.",
                duration_s=0.3,
                peak_amp=0.3,
            ),
            _DummyVad(None),
            _DummyStt(""),
            tts,
            corrector,
            router,
            kb,
            state,
            stop_event=stop_event,
        )
        assert resp == "Goodbye."
        assert stop_event.is_set() is True
        assert tts.spoken == []
        assert kb.list_unmatched() == []


def test_run_once_silently_ignores_unverified_speaker_and_logs(tmp_path: Path) -> None:
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    sec_cfg = SecurityConfig(
        delete_audio_after_stt=True,
        speaker_verification_enabled=True,
        speaker_threshold=0.5,
        audit_log_path=tmp_path / "audit.jsonl",
    )
    cfg = replace(base_cfg, debug=replace(base_cfg.debug, save_last_wav=False), security=sec_cfg)
    verifier = SpeakerVerifier(sec_cfg, encoder=_FakeEncoder(), keyring_backend=_MemoryKeyring())
    verifier.enroll_embeddings([verifier.embed(np.ones(1600, dtype=np.float32))])
    audit = AuditLogger(sec_cfg.audit_log_path)

    imposter_audio = np.ones(1600, dtype=np.float32) * -0.5
    stt = _DummyStt("should never transcribe")
    tts = _DummyTts()

    with patch("main.AudioCapture", _DummyCapture):
        out = run_once(
            cfg,
            _DummyVad(imposter_audio),
            stt,
            tts,
            speaker_verifier=verifier,
            audit_logger=audit,
        )

    assert out == ""
    assert stt.saw_nonzero is False
    assert tts.spoken == []
    assert np.all(imposter_audio == 0.0)
    lines = audit.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert "denied_below_threshold" in lines[0]


def test_handle_lockout_unlocks_on_valid_keyboard_password(tmp_path: Path) -> None:
    sec_cfg = SecurityConfig(
        delete_audio_after_stt=True,
        speaker_verification_enabled=True,
        max_failed_verifications=2,
        lockout_cooldown_seconds=(),
        audit_log_path=tmp_path / "audit.jsonl",
    )
    kr = _MemoryKeyring()
    lockout = LockoutManager(sec_cfg, keyring_backend=kr)
    lockout.set_password("secret99")
    lockout.record_failure()
    lockout.record_failure()
    assert lockout.is_locked_out is True

    audit = AuditLogger(sec_cfg.audit_log_path)
    attempts = iter(["wrong", "secret99"])
    unlocked = handle_lockout(
        lockout,
        audit_logger=audit,
        prompt_fn=lambda _msg: next(attempts),
    )

    assert unlocked is True
    assert lockout.is_locked_out is False
    assert "unlocked" in audit.path.read_text(encoding="utf-8")


def test_warn_if_threshold_unsafe_warns_below_point_four(capsys) -> None:
    from main import warn_if_threshold_unsafe

    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    unsafe_cfg = replace(
        base_cfg,
        security=replace(base_cfg.security, speaker_verification_enabled=True, speaker_threshold=0.22),
    )
    warn_if_threshold_unsafe(unsafe_cfg)
    assert "below 0.40" in capsys.readouterr().out

    safe_cfg = replace(
        base_cfg,
        security=replace(base_cfg.security, speaker_verification_enabled=True, speaker_threshold=0.55),
    )
    warn_if_threshold_unsafe(safe_cfg)
    assert capsys.readouterr().out == ""


def test_emit_and_speak_logs_stt_probs_and_run_once_reuses_persistent_capture(caplog) -> None:
    import logging
    from main import _emit_and_speak, run_once
    from core.stt import TranscriptionResult

    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    tts = _DummyTts()
    caplog.set_level(logging.INFO, logger="main")

    res = TranscriptionResult(
        text="open notepad",
        language="en",
        language_probability=0.99,
        avg_logprob=-0.21,
        no_speech_prob=0.03,
    )
    _emit_and_speak(base_cfg, res, 1.2, 0.4, tts)
    assert "avg_logprob=-0.210" in caplog.text
    assert "no_speech_prob=0.030" in caplog.text

    # Passed persistent capture must be reused (not stopped/closed) and queried for pre-roll.
    class _PersistentCaptureStub:
        def __init__(self) -> None:
            self.stopped = False
            self.pre_roll_calls = 0

        def get_pre_roll(self, _sec: float | None = None) -> np.ndarray:
            self.pre_roll_calls += 1
            return np.full(512, 0.05, dtype=np.float32)

        def stop(self) -> None:
            self.stopped = True

    class _PreRollCheckVad:
        def __init__(self) -> None:
            self.saw_initial = False

        def record_utterance(
            self,
            _src,
            should_abort=None,
            no_speech_timeout_s=None,
            initial_audio=None,
        ) -> np.ndarray | None:
            _ = should_abort, no_speech_timeout_s
            self.saw_initial = initial_audio is not None and initial_audio.size == 512
            return None

    cap_stub = _PersistentCaptureStub()
    vad_stub = _PreRollCheckVad()
    run_once(
        base_cfg,
        vad_stub,  # type: ignore[arg-type]
        _DummyStt("ignored"),
        tts,
        capture=cap_stub,  # type: ignore[arg-type]
    )
    assert cap_stub.pre_roll_calls == 1
    assert cap_stub.stopped is False
    assert vad_stub.saw_initial is True
