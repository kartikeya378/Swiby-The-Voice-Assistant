"""Phase C unit tests: retrieval-only Explain, Compare, Research, Fact-check, and Pros/Cons modes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import requests

from agents.web_agent import WebAllowlist, WebAgent
from agents.web_research import FACT_CHECK_DISCLAIMER, INSUFFICIENT_INFO_MSG
from core.config import WebAgentConfig
from kb.store import KnowledgeBase
from nlu.router import IntentRouter
from orchestrator.base import AgentContext
from orchestrator.gate import Orchestrator, PermissionGate
from orchestrator.planner import Planner, assert_trusted_command_source
from orchestrator.registry import AgentRegistry
from orchestrator.undo import UndoStack
from scripts.verify_audit import main as verify_audit_cli
from security.audit import AuditLogger
from security.speaker_id import VerificationResult


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None) -> None:
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.text = ""
        self.headers: dict[str, str] = {}

    def json(self) -> Any:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _ctx(intent: str, transcript: str = "") -> AgentContext:
    return AgentContext(
        speaker_score=0.8,
        high_confidence=True,
        raw_transcript=transcript,
        normalized_transcript=transcript,
        intent=intent,
    )


def _allowlist() -> WebAllowlist:
    return WebAllowlist(
        allowed_domains=frozenset(
            {"en.wikipedia.org", "duckduckgo.com", "html.duckduckgo.com", "lite.duckduckgo.com"}
        ),
        rss_feeds=(),
    )


@pytest.mark.parametrize(
    ("phrase", "expected_intent"),
    [
        ("Explain retrieval augmented generation", "web_explain"),
        ("Compare Python and Rust", "web_compare"),
        ("What is the difference between SQLite and PostgreSQL", "web_compare"),
        ("Research vector databases", "web_research"),
        ("Fact check Python was released in 1991", "web_fact_check"),
        ("Is it true that SQLite supports FTS5", "web_fact_check"),
        ("What are the advantages and disadvantages of SQLite", "web_pros_cons"),
        ("Water the advantages and disadvantages of SQLite.", "web_pros_cons"),
        ("Or the advantageous and disadvantageous of SQLite.", "web_pros_cons"),
        ("Pros and cons of microservices", "web_pros_cons"),
        ("Explained Python!", "web_explain"),
        ("What is Python?", "web_search"),
        ("What would you do if I said, compare Python and Rust?", "plan_dry_run"),
    ],
)
def test_phase_c_intent_routing(phrase: str, expected_intent: str) -> None:
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    router = IntentRouter(intents_path=intents_path, enable_semantic=False)
    match = router.match(phrase)
    assert match is not None
    assert match.intent == expected_intent
    assert match.needs_clarification is False


def test_fallback_phrase_extraction_when_semantic_omits_params(tmp_path: Path) -> None:
    def _mock_http(_url: str, **_k: Any) -> _FakeResponse:
        return _FakeResponse(
            json_data={
                "type": "standard",
                "title": "SQLite",
                "extract": "An advantage of SQLite is zero setup.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/SQLite"}},
            }
        )

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=_allowlist(),
            http_get_fn=_mock_http,
            ddg_search_fn=lambda _q, _t, _m: [
                {"title": "Python", "body": "Python is a language.", "href": "https://www.python.org/"}
            ],
            printer=lambda _s: None,
        )
        # Empty params={} simulating Tier 2/3 semantic hit
        pc = agent.run({}, _ctx("web_pros_cons", "Water the advantages and disadvantages of SQLite"))
        assert pc.success is True and "zero setup" in pc.message
        sr = agent.run({}, _ctx("web_search", "What is Python?"))
        assert sr.success is True and "Python" in sr.message


def test_phase_c_explain_compare_research_fact_check_and_pros_cons(tmp_path: Path) -> None:
    printed: list[str] = []
    http_urls_called: list[str] = []

    def _fake_http(url: str, **_kwargs: Any) -> _FakeResponse:
        http_urls_called.append(url)
        if "SQLite" in url:
            return _FakeResponse(
                json_data={
                    "type": "standard",
                    "title": "SQLite",
                    "extract": (
                        "SQLite is an embedded relational database engine. "
                        "A key advantage of SQLite is zero configuration setup. "
                        "A disadvantage is limited concurrent write throughput."
                    ),
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/SQLite"}},
                }
            )
        if "Rust" in url:
            return _FakeResponse(
                json_data={
                    "type": "standard",
                    "title": "Rust (programming language)",
                    "extract": "Rust is a general-purpose systems programming language emphasizing memory safety.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Rust_(programming_language)"}},
                }
            )
        if "PlainTopic" in url:
            return _FakeResponse(
                json_data={
                    "type": "standard",
                    "title": "PlainTopic",
                    "extract": "PlainTopic is a neutral concept defined in standard textbooks.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/PlainTopic"}},
                }
            )
        return _FakeResponse(status_code=404)

    def _fake_ddg(query: str, _timeout: float, _max: int) -> list[dict[str, str]]:
        q = query.lower()
        if "unknown_missing_topic" in q or "unfound_claim" in q:
            return []
        if "plaintopic" in q:
            return [
                {
                    "title": "PlainTopic Overview",
                    "body": "PlainTopic is documented in academic literature.",
                    "href": "https://example.org/plaintopic",
                }
            ]
        if "sqlite" in q and "advantages" in q:
            return [
                {
                    "title": "SQLite Trade-offs",
                    "body": "One benefit is single-file portability. A limitation is lack of built-in user access control.",
                    "href": "https://example.org/sqlite-tradeoffs",
                }
            ]
        if "sqlite" in q:
            return [
                {
                    "title": "SQLite Documentation",
                    "body": "SQLite stores databases in a single cross-platform file.",
                    "href": "https://www.sqlite.org/about.html",
                }
            ]
        if "1991" in q:
            return [
                {
                    "title": "History of Python - python.org",
                    "body": "Guido van Rossum first released Python 0.9.0 in February 1991.",
                    "href": "https://docs.python.org/3/faq/general.html",
                }
            ]
        return []

    now = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=_allowlist(),
            http_get_fn=_fake_http,
            ddg_search_fn=_fake_ddg,
            now_fn=lambda: now,
            printer=printed.append,
        )

        # 1. Explain: Wikipedia and DuckDuckGo shown separately, source attribution present, no URLs spoken
        exp = agent.run({"topic": "SQLite"}, _ctx("web_explain"))
        assert exp.success is True
        assert "According to Wikipedia, SQLite is an embedded relational database engine." in exp.message
        assert "DuckDuckGo" in exp.message and "http" not in exp.message.lower()
        assert "### Wikipedia" in printed[-1] and "### DuckDuckGo Search Results" in printed[-1]
        assert "https://www.sqlite.org/about.html" in printed[-1]
        # Never fetches result URLs
        assert all("sqlite.org" not in u for u in http_urls_called)

        # 2. Compare: independent side-by-side output, missing sources explicitly stated, no winner/ranking
        cmp_res = agent.run({"subject_a": "Rust", "subject_b": "Unknown_Missing_Topic"}, _ctx("web_compare"))
        assert cmp_res.success is True
        term = printed[-1]
        assert "### Subject A: Rust" in term and "### Subject B: Unknown_Missing_Topic" in term
        assert "Missing information:" in term
        for forbidden in ("winner", "recommend", "better", "superior", "best choice"):
            assert forbidden not in cmp_res.message.lower()
            assert forbidden not in term.lower()

        # 3. Research: organized by topic/source headings, no synthesized conclusions or "key findings"
        res_out = agent.run({"topic": "SQLite"}, _ctx("web_research"))
        assert res_out.success is True
        term_r = printed[-1]
        assert "## Topic: SQLite" in term_r
        assert "### Source: Wikipedia" in term_r and "### Source: DuckDuckGo" in term_r
        assert "key findings" not in term_r.lower()

        # 4. Fact-check: source discovery only, explicit disclaimer, zero verdict words
        fc = agent.run({"claim": "Python was released in 1991"}, _ctx("web_fact_check"))
        assert fc.success is True
        assert FACT_CHECK_DISCLAIMER in fc.message
        assert "https://docs.python.org/3/faq/general.html" in printed[-1]
        for verdict_word in ("verified", "debunked", "accurate", "confirmed true", "proven false"):
            assert verdict_word not in fc.message.lower()
            assert verdict_word not in printed[-1].lower()

        fc_miss = agent.run({"claim": "Unfound_Claim_XYZ"}, _ctx("web_fact_check"))
        assert fc_miss.success is False
        assert INSUFFICIENT_INFO_MSG in fc_miss.message
        assert FACT_CHECK_DISCLAIMER in fc_miss.message

        # 5. Advantages & disadvantages: only explicitly discussed excerpts shown; honest refusal if none found
        pc_ok = agent.run({"topic": "SQLite"}, _ctx("web_pros_cons"))
        assert pc_ok.success is True
        assert "advantage" in pc_ok.message.lower()
        assert "zero configuration" in printed[-1].lower()
        assert "concurrent write throughput" in printed[-1].lower()

        pc_none = agent.run({"topic": "PlainTopic"}, _ctx("web_pros_cons"))
        assert pc_none.success is False
        assert INSUFFICIENT_INFO_MSG in pc_none.message

        # 6. Complete insufficient info case across modes
        exp_miss = agent.run({"topic": "Unknown_Missing_Topic"}, _ctx("web_explain"))
        assert exp_miss.success is False and exp_miss.message == INSUFFICIENT_INFO_MSG

        cmp_miss = agent.run(
            {"subject_a": "Unknown_Missing_Topic", "subject_b": "Unknown_Missing_Topic"},
            _ctx("web_compare"),
        )
        assert cmp_miss.success is False and cmp_miss.message == INSUFFICIENT_INFO_MSG

        with pytest.raises(PermissionError):
            assert_trusted_command_source("web")


def test_phase_c_orchestrator_audit_and_dry_run(tmp_path: Path) -> None:
    calls = [0]

    def _mock_http(url: str, **_k: Any) -> _FakeResponse:
        calls[0] += 1
        return _FakeResponse(
            json_data={
                "type": "standard",
                "title": "SQLite",
                "extract": "SQLite is a C-language library implementing a SQL database engine.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/SQLite"}},
            }
        )

    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    router = IntentRouter(intents_path=intents_path, enable_semantic=False)
    log_path = tmp_path / "logs" / "audit.jsonl"
    audit = AuditLogger(log_path)
    undo_stack = UndoStack(max_entries=10)
    gate = PermissionGate(audit_logger=audit)
    verified = VerificationResult(verified=True, score=0.75, threshold=0.2, high_confidence=True)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=_allowlist(),
            http_get_fn=_mock_http,
            ddg_search_fn=lambda _q, _t, _m: [
                {"title": "SQLite Home", "body": "SQLite engine.", "href": "https://www.sqlite.org/"}
            ],
            printer=lambda _s: None,
        )
        registry = AgentRegistry([agent])
        orch = Orchestrator(registry, gate=gate, audit_logger=audit, undo_stack=undo_stack, allow_retry=True)
        planner = Planner(router=router, registry=registry)

        dry = planner.format_dry_run("compare SQLite and PostgreSQL", audit_logger=audit, score=0.75)
        assert "web_compare" in dry and "agent=web" in dry and "risk=low" in dry
        assert calls[0] == 0

        res = planner.execute_plan(planner.build_plan("explain SQLite", source="voice"), orch, verified, audit_logger=audit)
        assert res.success is True
        assert len(undo_stack.entries) == 0

    assert verify_audit_cli(log_path=log_path) == 0
