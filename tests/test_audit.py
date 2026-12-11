"""Tests for tamper-evident SHA-256 hash-chained AuditLogger and verify_audit.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_audit import main as verify_audit_cli
from security.audit import GENESIS_PREV_HASH, AuditLogger, verify_audit_log


def test_audit_logger_sha256_chain_and_persists_across_restart(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "audit.jsonl"
    audit1 = AuditLogger(log_path)
    e1 = audit1.log(
        score=0.71234,
        intent="system_exit",
        result="handled",
        timestamp="2026-12-09T13:00:00Z",
    )
    assert e1.prev_hash == GENESIS_PREV_HASH

    # Simulate process restart appending to the same log file
    audit2 = AuditLogger(log_path)
    e2 = audit2.log(
        score=0.1842,
        intent="speaker_verify",
        result="denied_below_threshold",
        timestamp="2026-12-09T13:01:00Z",
    )
    assert e2.prev_hash != GENESIS_PREV_HASH

    res = verify_audit_log(log_path)
    assert res.valid is True
    assert res.entries_checked == 2
    assert verify_audit_cli(log_path=log_path) == 0


def test_verify_audit_detects_tampered_line_or_broken_chain(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "audit.jsonl"
    audit = AuditLogger(log_path)
    audit.log(score=0.65, intent="system_time", result="handled", timestamp="2026-12-09T13:00:00Z")
    audit.log(score=0.15, intent="speaker_verify", result="denied_below_threshold", timestamp="2026-12-09T13:01:00Z")

    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["result"] = "tampered_allow"
    lines[0] = json.dumps(tampered)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = verify_audit_log(log_path)
    assert res.valid is False
    assert res.failed_line == 1
    assert verify_audit_cli(log_path=log_path) == 1
