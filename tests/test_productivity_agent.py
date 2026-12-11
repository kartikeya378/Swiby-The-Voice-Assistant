"""Tests for ProductivityAgent notes, to-dos, reminders, and APScheduler timers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.productivity_agent import ProductivityAgent, parse_duration_seconds
from core.config import ProductivityConfig
from kb.store import KnowledgeBase
from orchestrator.base import AgentContext


class _FakeScheduler:
    """In-memory stand-in for APScheduler BackgroundScheduler."""

    def __init__(self) -> None:
        self.running = True
        self.jobs: list[dict[str, Any]] = []

    def add_job(
        self,
        func: Any,
        *,
        trigger: str,
        run_date: Any,
        id: str,
        replace_existing: bool = True,
    ) -> None:
        self.jobs.append(
            {
                "func": func,
                "trigger": trigger,
                "run_date": run_date,
                "id": id,
                "replace_existing": replace_existing,
            }
        )

    def trigger_all(self) -> None:
        for job in list(self.jobs):
            job["func"]()


def _ctx(intent: str, transcript: str = "") -> AgentContext:
    return AgentContext(
        speaker_score=0.6,
        high_confidence=True,
        raw_transcript=transcript,
        normalized_transcript=transcript,
        intent=intent,
    )


@pytest.mark.parametrize(
    ("expr", "expected_seconds"),
    [
        ("10 minutes", 600),
        ("ten minutes", 600),
        ("five second", 5),
        ("1 hour 30 minutes", 5400),
        ("half an hour", 1800),
        ("twenty five seconds", 25),
        ("nonsense words", None),
    ],
)
def test_parse_duration_seconds(expr: str, expected_seconds: int | None) -> None:
    assert parse_duration_seconds(expr) == expected_seconds


def test_productivity_notes_and_todos_flow(tmp_path: Path) -> None:
    alerts: list[str] = []
    scheduler = _FakeScheduler()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = ProductivityAgent(
            kb=kb,
            config=ProductivityConfig(default_timer_minutes=5),
            scheduler=scheduler,
            notify_fn=alerts.append,
        )

        r_add_note = agent.run(
            {"text": "buy espresso beans tomorrow"},
            _ctx("productivity_note", "take a note: buy espresso beans tomorrow"),
        )
        assert r_add_note.success is True
        assert "Saved note" in r_add_note.message

        r_list = agent.run({}, _ctx("productivity_note_list", "list my notes"))
        assert "buy espresso beans tomorrow" in r_list.message

        r_search = agent.run({"query": "espresso"}, _ctx("knowledge_query"))
        assert r_search.success is True
        assert "buy espresso beans tomorrow" in r_search.message

        r_todo1 = agent.run({"task": "call dentist"}, _ctx("productivity_todo_add"))
        assert r_todo1.success is True
        r_todo2 = agent.run({"task": "pay rent"}, _ctx("productivity_todo_add"))
        assert r_todo2.success is True

        r_todos = agent.run({}, _ctx("productivity_todo_list"))
        assert "2 open task(s)" in r_todos.message
        assert "call dentist" in r_todos.message

        r_done = agent.run({"target": "dentist"}, _ctx("productivity_todo_done"))
        assert r_done.success is True
        assert "Completed task 1: call dentist." == r_done.message

        r_after = agent.run({}, _ctx("productivity_todo_list"))
        assert "1 open task(s)" in r_after.message
        assert "pay rent" in r_after.message


def test_productivity_timers_and_reminders_schedule_and_fire(tmp_path: Path) -> None:
    alerts: list[str] = []
    scheduler = _FakeScheduler()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = ProductivityAgent(
            kb=kb,
            config=ProductivityConfig(default_timer_minutes=5),
            scheduler=scheduler,
            notify_fn=alerts.append,
        )

        r_timer = agent.run(
            {"duration": "ten minutes"},
            _ctx("productivity_timer", "set a timer for ten minutes"),
        )
        assert r_timer.success is True
        assert r_timer.data["seconds"] == 600
        assert "10 minutes" in r_timer.message

        r_rem = agent.run(
            {"text": "stretch", "duration": "15 minutes"},
            _ctx("productivity_reminder", "remind me to stretch in 15 minutes"),
        )
        assert r_rem.success is True
        assert len(kb.list_reminders(include_fired=False)) == 1
        assert len(scheduler.jobs) == 2

        scheduler.trigger_all()
        assert any("Timer for 10 minutes is done." in a for a in alerts)
        assert any("Reminder: stretch." in a for a in alerts)
        assert kb.list_reminders(include_fired=False) == []
        assert len(kb.list_reminders(include_fired=True)) == 1
