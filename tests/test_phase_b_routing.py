"""Phase B regression tests: >=30 system/local phrases never reach WebAgent."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import ProductivityConfig, SystemAgentConfig
from kb.store import KnowledgeBase
from nlu.router import IntentRouter
from orchestrator.registry import AgentRegistry
from tests.test_router_20_commands import _FakeMiniLMEncoder


def _build_routers() -> list[IntentRouter]:
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    return [
        IntentRouter(intents_path=intents_path, enable_semantic=False),
        IntentRouter(intents_path=intents_path, encoder=_FakeMiniLMEncoder()),
    ]


SYSTEM_REGRESSION_PHRASES: list[tuple[str, str]] = [
    # Required 6 "Tell me about ..." priority phrases
    ("Tell me about my reminders.", "productivity_reminder"),
    ("Tell me about my battery.", "system_status"),
    ("Tell me about my notes.", "productivity_note_list"),
    ("Tell me about my timers.", "productivity_timer"),
    ("Tell me about the time.", "system_time"),
    ("Tell me about open applications.", "system_status"),
    # Time & Status
    ("What is the time?", "system_time"),
    ("What is the date?", "system_time"),
    ("What is the battery?", "system_status"),
    ("System status", "system_status"),
    ("Check CPU usage", "system_status"),
    # App control
    ("Open Chrome", "system_open_app"),
    ("Open Notepad", "system_open_app"),
    ("Launch calculator", "system_open_app"),
    ("Close Chrome", "system_close_app"),
    ("Close Notepad", "system_close_app"),
    # Volume, brightness, screenshot, file search, lock
    ("Set volume to 50", "system_volume"),
    ("Volume up", "system_volume"),
    ("Mute volume", "system_volume"),
    ("Set brightness to 70", "system_brightness"),
    ("Brightness down", "system_brightness"),
    ("Take a screenshot", "system_screenshot"),
    ("Find file budget", "system_file_search"),
    ("Lock screen", "security_lock"),
    # Notes, to-dos, timers, reminders
    ("Take a note: buy coffee", "productivity_note"),
    ("List my notes", "productivity_note_list"),
    ("Search my notes for docker", "knowledge_query"),
    ("Find my notes about docker", "knowledge_query"),
    ("Add buy milk to my todo list", "productivity_todo_add"),
    ("Show my todo list", "productivity_todo_list"),
    ("Mark buy milk as done", "productivity_todo_done"),
    ("Set a timer for five minutes", "productivity_timer"),
    ("Remind me to stretch in 10 minutes", "productivity_reminder"),
    # Media & session control
    ("Play music", "media_play"),
    ("Pause music", "media_pause"),
    ("Undo that", "system_undo"),
    ("List routines", "routine_list"),
    ("Bye", "system_exit"),
]


def test_regression_suite_has_at_least_30_phrases() -> None:
    assert len(SYSTEM_REGRESSION_PHRASES) >= 30


@pytest.mark.parametrize(("phrase", "expected_intent"), SYSTEM_REGRESSION_PHRASES)
def test_system_commands_never_route_to_web_agent(
    tmp_path: Path, phrase: str, expected_intent: str
) -> None:
    from agents.productivity_agent import ProductivityAgent
    from agents.system_agent import SystemAgent
    from agents.web_agent import WebAgent
    from core.config import WebAgentConfig

    root = Path(__file__).resolve().parent.parent
    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        registry = AgentRegistry(
            [
                SystemAgent(SystemAgentConfig(allowlist_path=root / "config" / "allowlist.yaml")),
                ProductivityAgent(kb, ProductivityConfig()),
                WebAgent(WebAgentConfig(), kb=kb),
            ]
        )
        for router in _build_routers():
            match = router.match(phrase)
            assert match is not None, f"Unmatched regression phrase: {phrase!r}"
            assert not match.intent.startswith("web_"), (
                f"System phrase {phrase!r} leaked to Web intent {match.intent!r}"
            )
            assert match.intent == expected_intent, (
                f"Phrase {phrase!r} routed to {match.intent!r} instead of {expected_intent!r}"
            )
            owner = registry.find_for_intent(match.intent)
            if owner is not None:
                assert owner.name != "web", f"Phrase {phrase!r} owned by WebAgent!"


@pytest.mark.parametrize(
    "search_phrase",
    [
        "Search for Python decorators",
        "Find information about RAG",
        "Search for the latest developments in AI",
        "Find websites explaining vector databases",
        "What are the advantages of Python?",
        "Look up SQLite FTS5",
        "Tell me about Alan Turing",
    ],
)
def test_phase_b_search_phrases_route_to_web_search(search_phrase: str) -> None:
    for router in _build_routers():
        match = router.match(search_phrase)
        assert match is not None
        assert match.intent == "web_search"
        assert match.needs_clarification is False
