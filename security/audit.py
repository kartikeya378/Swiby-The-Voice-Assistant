"""Tamper-evident append-only JSONL audit log with SHA-256 hash chaining."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from typing import Any

GENESIS_PREV_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    """Single hash-chained append-only audit log record."""

    timestamp: str
    score: float | None
    intent: str
    result: str
    prev_hash: str
    record_hash: str


@dataclass(frozen=True)
class AuditVerificationResult:
    """Outcome of verifying the SHA-256 chain of an audit JSONL file."""

    valid: bool
    entries_checked: int
    error: str | None = None
    failed_line: int | None = None


def _compute_record_hash(
    timestamp: str,
    score: float | None,
    intent: str,
    result: str,
    prev_hash: str,
) -> str:
    payload: dict[str, Any] = {
        "timestamp": timestamp,
        "score": score,
        "intent": intent,
        "result": result,
        "prev_hash": prev_hash,
    }
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _line_sha256(raw_line: str) -> str:
    return hashlib.sha256(raw_line.encode("utf-8")).hexdigest()


def verify_audit_log(log_path: Path) -> AuditVerificationResult:
    """Verify prev_hash and record_hash integrity across every record in a JSONL file."""
    resolved = log_path.resolve()
    if not resolved.is_file():
        return AuditVerificationResult(
            valid=False, entries_checked=0, error=f"Audit log not found: {resolved}", failed_line=0
        )

    expected_prev = GENESIS_PREV_HASH
    checked = 0
    with resolved.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.rstrip("\r\n")
            if not stripped.strip():
                return AuditVerificationResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"Blank line detected at line {line_no}.",
                    failed_line=line_no,
                )
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                return AuditVerificationResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"Malformed JSON at line {line_no}: {exc}",
                    failed_line=line_no,
                )

            if not isinstance(data, dict):
                return AuditVerificationResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"Non-object JSON record at line {line_no}.",
                    failed_line=line_no,
                )

            for field in ("timestamp", "score", "intent", "result", "prev_hash", "record_hash"):
                if field not in data:
                    return AuditVerificationResult(
                        valid=False,
                        entries_checked=checked,
                        error=f"Missing '{field}' at line {line_no}.",
                        failed_line=line_no,
                    )

            if str(data["prev_hash"]) != expected_prev:
                return AuditVerificationResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"prev_hash mismatch at line {line_no}.",
                    failed_line=line_no,
                )

            expected_record_hash = _compute_record_hash(
                timestamp=str(data["timestamp"]),
                score=data["score"],
                intent=str(data["intent"]),
                result=str(data["result"]),
                prev_hash=expected_prev,
            )
            if str(data["record_hash"]) != expected_record_hash:
                return AuditVerificationResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"record_hash mismatch at line {line_no} (record tampered).",
                    failed_line=line_no,
                )

            expected_prev = _line_sha256(stripped)
            checked += 1

    return AuditVerificationResult(valid=True, entries_checked=checked)


class AuditLogger:
    """Thread-safe append-only JSONL writer chaining each entry via SHA-256."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._lock = threading.Lock()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._prev_hash = self._read_tail_hash()

    def _read_tail_hash(self) -> str:
        if not self._log_path.is_file():
            return GENESIS_PREV_HASH
        last_line = ""
        with self._log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.rstrip("\r\n")
                if stripped:
                    last_line = stripped
        return _line_sha256(last_line) if last_line else GENESIS_PREV_HASH

    @property
    def path(self) -> Path:
        """Path to the append-only audit log file."""
        return self._log_path

    def log(
        self,
        score: float | None,
        intent: str,
        result: str,
        timestamp: str | None = None,
    ) -> AuditEntry:
        """Append one hash-chained audit entry to the log file."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        rounded_score = round(float(score), 4) if score is not None else None
        with self._lock:
            prev_hash = self._prev_hash
            record_hash = _compute_record_hash(
                timestamp=ts,
                score=rounded_score,
                intent=intent,
                result=result,
                prev_hash=prev_hash,
            )
            entry = AuditEntry(
                timestamp=ts,
                score=rounded_score,
                intent=intent,
                result=result,
                prev_hash=prev_hash,
                record_hash=record_hash,
            )
            line = json.dumps(asdict(entry), ensure_ascii=False)
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            self._prev_hash = _line_sha256(line)
        return entry
