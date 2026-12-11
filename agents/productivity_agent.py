"""Productivity agent: notes, to-dos, reminders, and APScheduler timers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Any, Callable

from core.config import ProductivityConfig
from kb.store import KnowledgeBase
from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel

_NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_UNIT_SECONDS: dict[str, int] = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
}

_PAIR_RE = re.compile(
    r"(?:(?P<num>\d+(?:\.\d+)?)\s*|(?P<wnum>[a-z]+(?:[\s-][a-z]+)?)\s+)"
    r"(?P<unit>hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b",
    flags=re.IGNORECASE,
)


def _parse_number_phrase(raw: str) -> float | None:
    cleaned = raw.strip().lower().replace("-", " ")
    try:
        return float(cleaned)
    except ValueError:
        pass

    parts = [p for p in cleaned.split() if p]
    if not parts:
        return None
    if len(parts) == 1 and parts[0] in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[parts[0]])
    if len(parts) == 2 and parts[0] in _NUMBER_WORDS and parts[1] in _NUMBER_WORDS:
        tens, ones = _NUMBER_WORDS[parts[0]], _NUMBER_WORDS[parts[1]]
        if tens >= 20 and ones < 10:
            return float(tens + ones)
    return None


def parse_duration_seconds(raw_duration: str) -> int | None:
    """Parse a spoken duration expression (e.g. 'ten minutes', '1h 30m') into seconds."""
    text = raw_duration.strip().lower()
    if not text:
        return None

    if "half an hour" in text or "half hour" in text:
        return 1800

    total_seconds = 0.0
    matched_any = False
    for match in _PAIR_RE.finditer(text):
        raw_num = match.group("num") or match.group("wnum") or ""
        num = _parse_number_phrase(raw_num)
        unit = _UNIT_SECONDS.get(match.group("unit").lower())
        if num is None or unit is None or num < 0:
            continue
        total_seconds += num * unit
        matched_any = True

    if not matched_any or total_seconds <= 0:
        return None
    return max(1, int(round(total_seconds)))


def format_duration(seconds: int) -> str:
    """Format seconds into a short spoken phrase."""
    if seconds % 3600 == 0:
        hrs = seconds // 3600
        return f"{hrs} hour" if hrs == 1 else f"{hrs} hours"
    if seconds % 60 == 0:
        mins = seconds // 60
        return f"{mins} minute" if mins == 1 else f"{mins} minutes"
    if seconds > 60:
        mins, rem = divmod(seconds, 60)
        return f"{mins} minutes and {rem} seconds"
    return f"{seconds} second" if seconds == 1 else f"{seconds} seconds"


def _default_notify(message: str) -> None:
    print(f"[Swiby Alert] {message}")


class ProductivityAgent(Agent):
    """Handles personal notes, to-dos, reminders, and countdown timers."""

    name = "productivity"
    intents = (
        "productivity_note",
        "productivity_note_list",
        "productivity_todo_add",
        "productivity_todo_list",
        "productivity_todo_done",
        "productivity_timer",
        "productivity_reminder",
    )

    def __init__(
        self,
        kb: KnowledgeBase,
        config: ProductivityConfig | None = None,
        scheduler: Any | None = None,
        notify_fn: Callable[[str], None] | None = None,
        risk_level: RiskLevel = "low",
    ) -> None:
        self.risk_level = risk_level
        self._kb = kb
        self._config = config or ProductivityConfig()
        self._scheduler = scheduler
        self._owns_scheduler = scheduler is None
        self._notify = notify_fn if notify_fn is not None else _default_notify

    def _ensure_scheduler(self) -> Any:
        if self._scheduler is None:
            from apscheduler.schedulers.background import BackgroundScheduler

            self._scheduler = BackgroundScheduler()
            self._scheduler.start()
        elif self._owns_scheduler and hasattr(self._scheduler, "running") and not self._scheduler.running:
            self._scheduler.start()
        return self._scheduler

    def _schedule_once(self, run_at: datetime, callback: Callable[[], None], job_id: str) -> None:
        scheduler = self._ensure_scheduler()
        scheduler.add_job(
            callback,
            trigger="date",
            run_date=run_at,
            id=job_id,
            replace_existing=True,
        )

    def shutdown(self, wait: bool = False) -> None:
        """Stop the background scheduler if owned by this agent."""
        if self._owns_scheduler and self._scheduler is not None:
            if getattr(self._scheduler, "running", False):
                self._scheduler.shutdown(wait=wait)

    def _handle_add_note(self, params: dict[str, Any]) -> AgentResult:
        text = str(params.get("text", "")).strip()
        if not text:
            return AgentResult(False, "Please tell me what you want to write down.")
        note_id = self._kb.add_note(text)

        def _verify_note(_res: AgentResult, nid: int = note_id) -> tuple[bool, str]:
            if any(n.id == nid for n in self._kb.list_notes(limit=25)):
                return True, "ok"
            return False, f"note #{nid} was not found in KB"

        def _undo_note(nid: int = note_id, txt: str = text) -> AgentResult:
            self._kb.delete_note(nid)
            return AgentResult(True, f"Removed note: {txt}.")

        return AgentResult(
            True,
            f"Saved note: {text}.",
            {"note_id": note_id},
            verify_fn=_verify_note,
            undo_fn=_undo_note,
        )

    def _handle_list_notes(self) -> AgentResult:
        notes = self._kb.list_notes(limit=5)
        if not notes:
            return AgentResult(True, "You have no saved notes yet.", {"notes": []})
        summary = "; ".join(f"{n.id}: {n.content}" for n in notes)
        return AgentResult(
            True,
            f"Your recent notes: {summary}.",
            {"notes": [n.content for n in notes]},
        )

    def _handle_search_notes(self, params: dict[str, Any]) -> AgentResult:
        query = str(params.get("query", "")).strip()
        notes = self._kb.search_notes(query, limit=5) if query else self._kb.list_notes(limit=5)
        if not notes:
            msg = (
                f"I found no notes matching {query}."
                if query
                else "You have no saved notes yet."
            )
            return AgentResult(True, msg, {"notes": []})
        summary = "; ".join(n.content for n in notes[:3])
        return AgentResult(
            True,
            f"Found {len(notes)} note(s): {summary}.",
            {"notes": [n.content for n in notes]},
        )

    def _handle_todo_add(self, params: dict[str, Any]) -> AgentResult:
        task = str(params.get("task", "")).strip()
        if not task:
            return AgentResult(False, "Please tell me what task to add.")
        todo_id = self._kb.add_todo(task)

        def _verify_todo(_res: AgentResult, tid: int = todo_id) -> tuple[bool, str]:
            rec = self._kb.get_todo(tid)
            if rec is None:
                return False, f"to-do #{tid} missing in KB"
            return True, "ok"

        def _undo_todo(tid: int = todo_id, t: str = task) -> AgentResult:
            self._kb.delete_todo(tid)
            return AgentResult(True, f"Removed to-do {tid}: {t}.")

        return AgentResult(
            True,
            f"Added to-do number {todo_id}: {task}.",
            {"todo_id": todo_id, "task": task},
            verify_fn=_verify_todo,
            undo_fn=_undo_todo,
        )

    def _handle_todo_list(self) -> AgentResult:
        todos = self._kb.list_todos(include_done=False, limit=10)
        if not todos:
            return AgentResult(True, "Your to-do list is empty.", {"todos": []})
        summary = ", ".join(f"{t.id}: {t.task}" for t in todos)
        return AgentResult(
            True,
            f"You have {len(todos)} open task(s): {summary}.",
            {"todos": [{"id": t.id, "task": t.task} for t in todos]},
        )

    def _handle_todo_done(self, params: dict[str, Any]) -> AgentResult:
        target = str(params.get("target", "")).strip()
        if not target:
            return AgentResult(False, "Please specify which task to mark done.")
        updated = self._kb.complete_todo(target)
        if updated is None:
            return AgentResult(False, f"No open task matching '{target}' was found.")

        def _verify_done(_res: AgentResult, tid: int = updated.id) -> tuple[bool, str]:
            rec = self._kb.get_todo(tid)
            if rec is None or not rec.done:
                return False, f"task #{tid} was not marked completed"
            return True, "ok"

        def _undo_done(tid: int = updated.id, t: str = updated.task) -> AgentResult:
            self._kb.reopen_todo(tid)
            return AgentResult(True, f"Reopened task {tid}: {t}.")

        return AgentResult(
            True,
            f"Completed task {updated.id}: {updated.task}.",
            {"todo_id": updated.id, "task": updated.task},
            verify_fn=_verify_done,
            undo_fn=_undo_done,
        )

    def _handle_timer(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        raw_duration = str(params.get("duration", "")).strip()
        if raw_duration:
            seconds = parse_duration_seconds(raw_duration)
            if seconds is None:
                return AgentResult(False, f"I didn't understand the duration '{raw_duration}'.")
        else:
            seconds = parse_duration_seconds(context.normalized_transcript)
            if seconds is None:
                seconds = self._config.default_timer_minutes * 60

        due_at = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        spoken_len = format_duration(seconds)
        job_id = f"timer_{int(due_at.timestamp() * 1000)}"
        self._schedule_once(
            due_at,
            lambda label=spoken_len: self._notify(f"Timer for {label} is done."),
            job_id=job_id,
        )
        return AgentResult(
            True,
            f"Timer set for {spoken_len}.",
            {"seconds": seconds, "due_at": due_at.isoformat(), "job_id": job_id},
        )

    def _handle_reminder(self, params: dict[str, Any]) -> AgentResult:
        text = str(params.get("text", "")).strip()
        raw_duration = str(params.get("duration", "")).strip()
        if not text:
            return AgentResult(False, "Please tell me what to remind you about.")
        seconds = parse_duration_seconds(raw_duration)
        if seconds is None:
            return AgentResult(False, f"Please tell me a valid reminder time instead of '{raw_duration}'.")

        due_at = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        reminder_id = self._kb.add_reminder(text=text, due_at=due_at.isoformat())
        spoken_len = format_duration(seconds)

        def _fire(rid: int = reminder_id, msg: str = text) -> None:
            self._kb.mark_reminder_fired(rid)
            self._notify(f"Reminder: {msg}.")

        self._schedule_once(due_at, _fire, job_id=f"reminder_{reminder_id}")
        return AgentResult(
            True,
            f"I'll remind you to {text} in {spoken_len}.",
            {"reminder_id": reminder_id, "seconds": seconds, "due_at": due_at.isoformat()},
        )

    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        """Dispatch the productivity intent to its pre-written handler."""
        intent = context.intent or str(params.get("_intent", ""))
        if intent == "productivity_note":
            return self._handle_add_note(params)
        if intent == "productivity_note_list":
            return self._handle_list_notes()
        if intent == "knowledge_query":
            return self._handle_search_notes(params)
        if intent == "productivity_todo_add":
            return self._handle_todo_add(params)
        if intent == "productivity_todo_list":
            return self._handle_todo_list()
        if intent == "productivity_todo_done":
            return self._handle_todo_done(params)
        if intent == "productivity_timer":
            return self._handle_timer(params, context)
        if intent == "productivity_reminder":
            return self._handle_reminder(params)
        return AgentResult(False, f"Unsupported productivity intent: {intent}")
