"""Unit tests for agentic layer: context memory, planning, verify/retry, undo, routines, dry-run."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agents.productivity_agent import ProductivityAgent
from agents.system_agent import (
    AllowlistedApp,
    FileSearchConfig,
    SystemActions,
    SystemAgent,
    SystemAllowlist,
)
from core.config import (
    AudioConfig,
    NluConfig,
    ProductivityConfig,
    SecurityConfig,
    SystemAgentConfig,
    load_config,
)
from core.stt import TranscriptionResult
from core.wake import VadSttWakeDetector
from kb.store import KnowledgeBase
from main import SessionState, _handle_nlu
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentRouter
from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel
from orchestrator.context import ContextMemory
from orchestrator.gate import Orchestrator, PermissionGate
from orchestrator.planner import Planner, assert_trusted_command_source
from orchestrator.routines import RoutineManager
from orchestrator.undo import UndoStack
from orchestrator.verify import execute_with_verify
from security.audit import AuditLogger, verify_audit_log
from security.lockout import LockoutManager
from security.speaker_id import SpeakerVerifier, VerificationResult
from tests.test_speaker_id import _FakeEncoder, _MemoryKeyring


def _router() -> IntentRouter:
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    return IntentRouter(intents_path=intents_path, enable_semantic=False)


def _corrector(tmp_path: Path) -> VocabularyCorrector:
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby, swee-bee, dooby]\nentries: []\n",
        encoding="utf-8",
    )
    return VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )


def test_context_memory_keeps_10_turns_and_resolves_followups() -> None:
    mem = ContextMemory(max_turns=10)
    for i in range(12):
        mem.record_turn(
            raw_text=f"turn {i}",
            normalized_text=f"turn {i}",
            intent="system_time",
            entities={},
            result_message=f"res {i}",
        )
    assert len(mem.turns) == 10
    assert mem.turns[0].raw_text == "turn 2"

    mem.record_turn("open notepad", "open notepad", "system_open_app", {"app": "notepad"})
    assert mem.resolve_followup("open it again") == "open notepad"
    assert mem.resolve_followup("close that") == "close notepad"

    mem.record_turn("set volume to 30", "set volume to 30", "system_volume", {"level": "30"})
    assert mem.resolve_followup("make it louder") == "volume up"
    assert mem.resolve_followup("make it quieter") == "volume down"

    mem.record_turn("set brightness to 50", "set brightness to 50", "system_brightness", {"level": "50"})
    assert mem.resolve_followup("make it louder") == "brightness up"
    assert mem.resolve_followup("turn it down") == "brightness down"

    mem.record_turn("weather in Tokyo", "weather in Tokyo", "web_weather", {"location": "Tokyo"})
    assert mem.resolve_followup("what about tomorrow") == "weather in Tokyo tomorrow"


def test_followup_window_still_runs_speaker_verification(tmp_path: Path) -> None:
    import threading
    import time

    corrector = _corrector(tmp_path)
    sec_cfg = SecurityConfig(delete_audio_after_stt=True, speaker_verification_enabled=True, speaker_threshold=0.5)
    verifier = SpeakerVerifier(sec_cfg, encoder=_FakeEncoder(), keyring_backend=_MemoryKeyring())
    verifier.enroll_embeddings([verifier.embed(np.ones(1600, dtype=np.float32))])
    audit = AuditLogger(tmp_path / "audit.jsonl")

    imposter_clip = np.ones(1600, dtype=np.float32) * -0.5
    owner_clip = np.ones(1600, dtype=np.float32) * 0.5

    class _SeqVad:
        def __init__(self, clips: list[np.ndarray]) -> None:
            self._clips = deque(clips)

        def record_utterance(self, _src, should_abort=None, no_speech_timeout_s=None):
            return self._clips.popleft() if self._clips else None

    class _SeqStt:
        def __init__(self, texts: list[str]) -> None:
            self._texts = deque(texts)

        def transcribe_with_info(self, _audio):
            return TranscriptionResult(self._texts.popleft(), "en", 0.99)

    detector = VadSttWakeDetector(
        vad=_SeqVad([imposter_clip, owner_clip]),
        stt=_SeqStt(["open notepad"]),
        corrector=corrector,
        audio_config=AudioConfig(16000, 1, "float32", 512, None, None, 5.0),
        router=_router(),
        speaker_verifier=verifier,
        audit_logger=audit,
    )
    outcome = detector.wait_for_utterance(
        None,
        threading.Event(),
        followup_deadline=time.monotonic() + 8.0,
    )
    assert outcome is not None
    assert outcome.trigger == "wake:followup"
    assert outcome.result is not None and outcome.result.text == "open notepad"
    assert "denied_below_threshold" in audit.path.read_text(encoding="utf-8")
    assert verify_audit_log(audit.path).valid is True


def test_verify_and_retry_once_on_failure_and_reports_honestly(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "audit.jsonl")

    attempts_pass = [0]

    def _flaky_action() -> AgentResult:
        attempts_pass[0] += 1
        return AgentResult(
            True,
            "Applied.",
            verify_fn=lambda _res: (attempts_pass[0] >= 2, "not ready yet" if attempts_pass[0] < 2 else "ok"),
        )

    out_ok = execute_with_verify(_flaky_action, allow_retry=True, audit_logger=audit, score=0.7, intent="test_op")
    assert out_ok.retried is True
    assert out_ok.verified is True
    assert out_ok.result.success is True
    assert attempts_pass[0] == 2

    attempts_fail = [0]

    def _always_fails_verify() -> AgentResult:
        attempts_fail[0] += 1
        return AgentResult(True, "Applied.", verify_fn=lambda _res: (False, "state unchanged"))

    out_fail = execute_with_verify(_always_fails_verify, allow_retry=True, audit_logger=audit, score=0.7, intent="test_op")
    assert attempts_fail[0] == 2  # Initial attempt + single retry only
    assert out_fail.retried is True
    assert out_fail.verified is False
    assert out_fail.result.success is False
    assert "after retry" in out_fail.result.message
    assert verify_audit_log(audit.path).valid is True


def test_undo_stack_max_10_and_restores_volume_brightness_and_closed_app(tmp_path: Path) -> None:
    stack = UndoStack(max_entries=10)
    for i in range(12):
        stack.push(f"act {i}", "test", lambda idx=i: AgentResult(True, f"undone {idx}"))
    assert len(stack.entries) == 10
    assert stack.peek() is not None and stack.peek().description == "act 11"

    state_hw = {"volume": 40, "brightness": 70, "reopened": []}
    allowlist = SystemAllowlist(
        apps={"notepad": AllowlistedApp(key="notepad", aliases=("notepad",), command=("notepad.exe",))},
        file_search=FileSearchConfig(directories=(), max_results=5, max_depth=3),
        screenshots_dir=tmp_path / "shots",
    )
    sys_agent = SystemAgent(
        SystemAgentConfig(tmp_path / "allowlist.yaml"),
        allowlist=allowlist,
        actions=SystemActions(
            open_app_fn=lambda app: state_hw["reopened"].append(app.key) or f"Opened {app.key}.",
            close_app_fn=lambda _app: 1,
            get_volume_fn=lambda: int(state_hw["volume"]),
            set_volume_fn=lambda v: state_hw.__setitem__("volume", max(0, min(100, v))) or int(state_hw["volume"]),
            get_brightness_fn=lambda: int(state_hw["brightness"]),
            set_brightness_fn=lambda b: state_hw.__setitem__("brightness", max(0, min(100, b))) or int(state_hw["brightness"]),
        ),
    )

    audit = AuditLogger(tmp_path / "audit.jsonl")
    undo_stack = UndoStack(max_entries=10)
    orch = Orchestrator([sys_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit, undo_stack=undo_stack)
    router = _router()
    corrector = _corrector(tmp_path)
    kb = KnowledgeBase(tmp_path / "swiby.db")
    sess = SessionState(undo_stack=undo_stack)
    ver = VerificationResult(verified=True, score=0.8, threshold=0.2, high_confidence=True)

    with kb:
        _handle_nlu("set volume to 85", corrector, router, kb, sess, orchestrator=orch, verification=ver, audit_logger=audit)
        assert state_hw["volume"] == 85
        _handle_nlu("set brightness to 30", corrector, router, kb, sess, orchestrator=orch, verification=ver, audit_logger=audit)
        assert state_hw["brightness"] == 30
        _handle_nlu("close notepad", corrector, router, kb, sess, orchestrator=orch, verification=ver, audit_logger=audit)

        r1 = _handle_nlu("undo that", corrector, router, kb, sess, orchestrator=orch, verification=ver, audit_logger=audit)
        assert "Reopened notepad" in r1.response_text
        assert state_hw["reopened"] == ["notepad"]

        r2 = _handle_nlu("undo that", corrector, router, kb, sess, orchestrator=orch, verification=ver, audit_logger=audit)
        assert "Restored brightness to 70" in r2.response_text
        assert state_hw["brightness"] == 70

        r3 = _handle_nlu("undo that", corrector, router, kb, sess, orchestrator=orch, verification=ver, audit_logger=audit)
        assert "Restored volume to 40" in r3.response_text
        assert state_hw["volume"] == 40

    assert verify_audit_log(audit.path).valid is True


class _SplitRiskAgent(Agent):
    name = "split"
    intents = ("system_open_app", "security_lock", "system_time")
    risk_level: RiskLevel = "low"

    def __init__(self, fail_once: bool = False) -> None:
        self.calls: list[str] = []
        self._fail_once = fail_once

    def risk_level_for(self, intent: str) -> RiskLevel:
        return "high" if intent == "security_lock" else "low"

    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        self.calls.append(context.intent)
        if self._fail_once and context.intent == "system_open_app":
            self._fail_once = False
            return AgentResult(False, "could not open app")
        return AgentResult(True, f"ran {context.intent}")


def test_multistep_planner_per_step_high_risk_pin_and_failure_continue_flow(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "audit.jsonl")
    kr = _MemoryKeyring()
    sec_cfg = SecurityConfig(delete_audio_after_stt=True, speaker_verification_enabled=True)
    lockout = LockoutManager(sec_cfg, keyring_backend=kr)
    lockout.set_pin("7788")

    pin_prompts: list[str] = []
    agent = _SplitRiskAgent()
    gate = PermissionGate(
        audit_logger=audit,
        lockout_manager=lockout,
        spoken_confirm=lambda _intent: True,
        keyboard_pin_prompt=lambda intent: pin_prompts.append(intent) or "7788",
    )
    orch = Orchestrator([agent], gate=gate, audit_logger=audit)
    planner = Planner(_router(), orch.registry)
    ver = VerificationResult(verified=True, score=0.75, threshold=0.2, high_confidence=True)

    # Multi-step: low-risk open notepad runs first; high-risk lock pauses for PIN only at step 2.
    plan = planner.build_plan("open notepad then lock screen", source="voice")
    assert len(plan.steps) == 2
    assert plan.steps[0].risk_level == "low"
    assert plan.steps[1].risk_level == "high"

    res = planner.execute_plan(plan, orch, ver, audit_logger=audit)
    assert res.success is True
    assert agent.calls == ["system_open_app", "security_lock"]
    assert pin_prompts == ["security_lock"]

    # Step 1 failure pauses and asks to continue; "yes" runs step 2.
    failing_agent = _SplitRiskAgent(fail_once=True)
    orch2 = Orchestrator([failing_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
    planner2 = Planner(_router(), orch2.registry)
    sess = SessionState()
    corrector = _corrector(tmp_path)
    kb = KnowledgeBase(tmp_path / "swiby.db")

    with kb:
        r_fail = _handle_nlu(
            "open notepad then what time is it",
            corrector,
            _router(),
            kb,
            sess,
            orchestrator=orch2,
            planner=planner2,
            verification=ver,
            audit_logger=audit,
        )
        assert "failed" in r_fail.response_text.lower()
        assert "continue" in r_fail.response_text.lower()
        assert sess.pending_plan is not None
        assert failing_agent.calls == ["system_open_app"]

        r_cont = _handle_nlu(
            "yes",
            corrector,
            _router(),
            kb,
            sess,
            orchestrator=orch2,
            planner=planner2,
            verification=ver,
            audit_logger=audit,
        )
        assert "ran system_time" in r_cont.response_text
        assert sess.pending_plan is None
        assert failing_agent.calls == ["system_open_app", "system_time"]

    assert verify_audit_log(audit.path).valid is True


def test_routines_dry_run_and_untrusted_source_isolation(tmp_path: Path) -> None:
    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    routines = RoutineManager(cfg.orchestrator.routines_path)
    assert any(r.name == "study mode" for r in routines.list_routines())

    opened: list[str] = []
    hw = {"muted": False, "brightness": 80}
    allowlist = SystemAllowlist(
        apps={"notepad": AllowlistedApp(key="notepad", aliases=("notepad",), command=("notepad.exe",))},
        file_search=FileSearchConfig(directories=(), max_results=5, max_depth=3),
        screenshots_dir=tmp_path / "shots",
    )
    sys_agent = SystemAgent(
        cfg.system,
        allowlist=allowlist,
        actions=SystemActions(
            open_app_fn=lambda a: opened.append(a.key) or f"Opened {a.key}.",
            set_mute_fn=lambda m: hw.__setitem__("muted", m) or m,
            get_mute_fn=lambda: bool(hw["muted"]),
            get_brightness_fn=lambda: int(hw["brightness"]),
            set_brightness_fn=lambda b: hw.__setitem__("brightness", b) or b,
        ),
    )
    kb = KnowledgeBase(tmp_path / "swiby.db")

    class _FakeSched:
        def __init__(self) -> None:
            self.jobs = []

        def add_job(self, *args, **kwargs) -> None:
            self.jobs.append((args, kwargs))

    sched = _FakeSched()
    prod_agent = ProductivityAgent(kb, ProductivityConfig(5), scheduler=sched)
    audit = AuditLogger(tmp_path / "audit.jsonl")
    orch = Orchestrator([sys_agent, prod_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
    router = _router()
    planner = Planner(router, orch.registry, routine_manager=routines)
    corrector = _corrector(tmp_path)
    sess = SessionState()
    ver = VerificationResult(verified=True, score=0.8, threshold=0.2, high_confidence=True)

    with kb:
        # Dry-run previews routine steps and risk levels without executing anything.
        dry = _handle_nlu(
            "what would you do if I said run study mode",
            corrector,
            router,
            kb,
            sess,
            orchestrator=orch,
            planner=planner,
            routine_manager=routines,
            verification=ver,
            audit_logger=audit,
        )
        assert "Dry-run" in dry.response_text
        assert "risk=low" in dry.response_text
        assert opened == []
        assert hw["muted"] is False
        assert sched.jobs == []

        listed = _handle_nlu(
            "list routines",
            corrector,
            router,
            kb,
            sess,
            orchestrator=orch,
            planner=planner,
            routine_manager=routines,
            verification=ver,
            audit_logger=audit,
        )
        assert "study mode" in listed.response_text

        ran = _handle_nlu(
            "run study mode",
            corrector,
            router,
            kb,
            sess,
            orchestrator=orch,
            planner=planner,
            routine_manager=routines,
            verification=ver,
            audit_logger=audit,
        )
        assert hw["muted"] is True
        assert hw["brightness"] == 60
        assert opened == ["notepad"]
        assert len(sched.jobs) == 1
        assert "Timer set for 25 minutes" in ran.response_text

    # Prompt-injection rule: untrusted sources cannot enter Planner.
    for bad_source in ("file", "web", "ocr", "kb"):
        with pytest.raises(PermissionError):
            assert_trusted_command_source(bad_source)
        with pytest.raises(PermissionError):
            planner.build_plan("open notepad", source=bad_source)

    assert verify_audit_log(audit.path).valid is True
