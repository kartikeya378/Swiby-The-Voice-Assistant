"""Bounded undo stack for reversible agent actions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from orchestrator.base import AgentResult
from security.audit import AuditLogger


@dataclass(frozen=True)
class UndoEntry:
    """Single reversible action pushed onto UndoStack."""

    description: str
    intent: str
    undo_fn: Callable[[], AgentResult]
    timestamp: str = ""


class UndoStack:
    """LIFO stack keeping the last N reversible actions (default 10)."""

    def __init__(self, max_entries: int = 10) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1.")
        self._max_entries = max_entries
        self._stack: deque[UndoEntry] = deque(maxlen=max_entries)

    @property
    def max_entries(self) -> int:
        """Maximum undo records retained."""
        return self._max_entries

    @property
    def entries(self) -> tuple[UndoEntry, ...]:
        """Current undo entries ordered oldest to most recent."""
        return tuple(self._stack)

    def can_undo(self) -> bool:
        """Return True when at least one reversible action is available."""
        return len(self._stack) > 0

    def peek(self) -> UndoEntry | None:
        """Return the latest UndoEntry without removing it."""
        return self._stack[-1] if self._stack else None

    def clear(self) -> None:
        """Remove all stored undo entries."""
        self._stack.clear()

    def push(
        self,
        description: str,
        intent: str,
        undo_fn: Callable[[], AgentResult],
        timestamp: str | None = None,
    ) -> UndoEntry:
        """Push a reversible action onto the stack."""
        entry = UndoEntry(
            description=description,
            intent=intent,
            undo_fn=undo_fn,
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        )
        self._stack.append(entry)
        return entry

    def undo_last(
        self,
        audit_logger: AuditLogger | None = None,
        score: float | None = None,
    ) -> AgentResult:
        """Pop and run the latest undo action, logging the outcome to AuditLogger."""
        if not self._stack:
            return AgentResult(True, "There is nothing to undo.")

        entry = self._stack.pop()
        try:
            res = entry.undo_fn()
        except Exception as exc:
            if audit_logger is not None:
                audit_logger.log(score=score, intent=f"undo:{entry.intent}", result="undo_failed")
            return AgentResult(False, f"Failed to undo '{entry.description}': {exc}")

        if audit_logger is not None:
            audit_logger.log(
                score=score,
                intent=f"undo:{entry.intent}",
                result="undo_executed" if res.success else "undo_failed",
            )
        return res
