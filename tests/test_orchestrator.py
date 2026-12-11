"""Tests for Agent base class, PermissionGate risk tiers, and Orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.base import Agent as AgentsBaseAgent
from orchestrator import (
    Agent,
    AgentContext,
    AgentRegistry,
    AgentResult,
    Orchestrator,
    PermissionGate,
    RiskLevel,
)
from core.config import SecurityConfig
from security.audit import AuditLogger
from security.lockout import LockoutManager
from security.speaker_id import VerificationResult
from tests.test_speaker_id import _MemoryKeyring


class _DummyAgent(Agent):
    def __init__(self, name: str, intents: tuple[str, ...], risk_level: RiskLevel) -> None:
        self.name = name
        self.intents = intents
        self.risk_level = risk_level
        self.calls: list[dict[str, Any]] = []

    def run(self, params: dict[str, Any], _context: AgentContext) -> AgentResult:
        self.calls.append(params)
        return AgentResult(success=True, message=f"{self.name}:{params.get('arg', 'ok')}")


def _context() -> AgentContext:
    return AgentContext(
        speaker_score=0.5,
        high_confidence=True,
        raw_transcript="test",
        normalized_transcript="test",
    )


def test_permission_gate_enforces_low_medium_high_tiers(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "audit.jsonl")
    kr = _MemoryKeyring()
    lockout = LockoutManager(SecurityConfig(delete_audio_after_stt=True), keyring_backend=kr)
    lockout.set_pin("4321")

    low_agent = _DummyAgent("low", ("ping",), "low")
    med_agent = _DummyAgent("med", ("open_app",), "medium")
    high_agent = _DummyAgent("high", ("wipe_kb",), "high")

    gate = PermissionGate(
        audit_logger=audit,
        lockout_manager=lockout,
        spoken_confirm=lambda _intent: True,
        keyboard_pin_prompt=lambda _intent: "4321",
    )
    orch = Orchestrator([low_agent, med_agent, high_agent], gate=gate, audit_logger=audit)

    low_verify = VerificationResult(verified=True, score=0.30, threshold=0.25, high_confidence=False)
    high_verify = VerificationResult(verified=True, score=0.60, threshold=0.25, high_confidence=True)
    bad_verify = VerificationResult(verified=False, score=0.10, threshold=0.25, high_confidence=False)

    # Low risk passes on base voice match; fails on unverified voice.
    r1 = orch.dispatch("ping", {"arg": "1"}, _context(), low_verify)
    assert r1 is not None and r1.success is True
    r_bad = orch.dispatch("ping", {}, _context(), bad_verify)
    assert r_bad is not None and r_bad.success is False

    # Medium risk denies low-confidence voice, allows high-confidence voice.
    r2_deny = orch.dispatch("open_app", {}, _context(), low_verify)
    assert r2_deny is not None and r2_deny.success is False
    r2_ok = orch.dispatch("open_app", {"arg": "notes"}, _context(), high_verify)
    assert r2_ok is not None and r2_ok.success is True

    # High risk requires spoken confirm + valid keyboard PIN.
    r3_ok = orch.dispatch("wipe_kb", {"arg": "confirmed"}, _context(), low_verify)
    assert r3_ok is not None and r3_ok.success is True

    bad_pin_gate = PermissionGate(
        audit_logger=audit,
        lockout_manager=lockout,
        spoken_confirm=lambda _intent: True,
        keyboard_pin_prompt=lambda _intent: "0000",
    )
    r3_bad_pin = bad_pin_gate.authorize("wipe_kb", "high", high_verify)
    assert r3_bad_pin.allowed is False
    assert "Invalid keyboard PIN" in r3_bad_pin.reason


def test_agent_registry_registers_finds_and_prevents_duplicates() -> None:
    assert Agent is AgentsBaseAgent

    a1 = _DummyAgent("sys", ("system_time", "system_status"), "low")
    a2 = _DummyAgent("media", ("media_play",), "low")
    registry = AgentRegistry([a1])
    registry.register(a2)

    assert registry.get("sys") is a1
    assert registry.find_for_intent("system_status") is a1
    assert registry.find_for_intent("media_play") is a2
    assert registry.find_for_intent("unknown") is None
    assert registry.supported_intents() == ("system_time", "system_status", "media_play")
    assert len(registry.all_agents()) == 2

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_DummyAgent("sys", ("other",), "low"))

    registry.unregister("media")
    assert registry.get("media") is None
