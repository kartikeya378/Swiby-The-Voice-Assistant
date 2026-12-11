"""Phase A1/A2 tests for WebAgent: allowlist, redirects, KB TTL cache, offline fallback, weather, currency, Wikipedia, RSS, preferences, and orchestrator rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import requests

from agents.web_agent import (
    RssFeedConfig,
    SafeHttpClient,
    WebAllowlist,
    WebAgent,
    load_web_allowlist,
)
from agents.web_client import (
    BlockedDomainError,
    SearchRateLimitError,
    load_rss_feeds,
    validate_allowed_url,
)
from core.config import WebAgentConfig
from kb.store import KnowledgeBase
from nlu.router import IntentRouter
from orchestrator.base import Agent, AgentContext, AgentResult
from orchestrator.gate import Orchestrator, PermissionGate
from orchestrator.planner import Planner, assert_trusted_command_source
from orchestrator.registry import AgentRegistry
from orchestrator.undo import UndoStack
from orchestrator.verify import execute_with_verify
from scripts.verify_audit import main as verify_audit_cli
from security.audit import AuditLogger
from security.speaker_id import VerificationResult


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        json_error: Exception | None = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self._json_error = json_error
        self.text = text
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _ctx(intent: str, transcript: str = "") -> AgentContext:
    return AgentContext(
        speaker_score=0.7,
        high_confidence=True,
        raw_transcript=transcript,
        normalized_transcript=transcript,
        intent=intent,
    )


def _mock_allowlist_with_rss() -> WebAllowlist:
    return WebAllowlist(
        allowed_domains=frozenset(
            {
                "api.open-meteo.com",
                "geocoding-api.open-meteo.com",
                "en.wikipedia.org",
                "feeds.mock-news.test",
                "atom.mock-news.test",
            }
        ),
        rss_feeds=(
            RssFeedConfig("Mock World", "https://feeds.mock-news.test/world.xml", "Mock Publisher"),
            RssFeedConfig("Mock Tech", "https://atom.mock-news.test/tech.atom", "Mock Tech"),
        ),
    )


def test_load_default_web_allowlist_and_approved_rss_config() -> None:
    root = Path(__file__).resolve().parent.parent
    al = load_web_allowlist(root / "config" / "allowlist.yaml")
    for host in (
        "api.open-meteo.com",
        "geocoding-api.open-meteo.com",
        "en.wikipedia.org",
        "feeds.bbci.co.uk",
        "news.ycombinator.com",
        "feeds.arstechnica.com",
        "duckduckgo.com",
        "html.duckduckgo.com",
        "lite.duckduckgo.com",
    ):
        assert host in al.allowed_domains
    # Explicitly excluded per owner decision / allowlist policy
    assert "api.frankfurter.app" not in al.allowed_domains
    assert "api.frankfurter.dev" not in al.allowed_domains
    assert "www.bing.com" not in al.allowed_domains

    feeds = load_rss_feeds(root / "config" / "rss_feeds.yaml")
    assert len(feeds) == 4
    assert {f.name for f in feeds} == {
        "BBC World News",
        "BBC Technology",
        "Hacker News Front Page",
        "Ars Technica",
    }


def test_domain_allowlist_blocks_unlisted_domains_and_redirects() -> None:
    allowed = frozenset({"en.wikipedia.org"})
    validate_allowed_url("https://en.wikipedia.org/api/rest_v1/page/summary/Python", allowed)

    with pytest.raises(PermissionError, match="not in the web allowlist"):
        validate_allowed_url("https://evil.example.com/secret", allowed)
    with pytest.raises(PermissionError):
        validate_allowed_url("file:///C:/Windows/win.ini", allowed)
    with pytest.raises(PermissionError):
        validate_allowed_url("https://user:pass@en.wikipedia.org/", allowed)

    calls: list[dict[str, Any]] = []

    def _redirect_get(url: str, **kwargs: Any) -> _FakeResponse:
        calls.append({"url": url, **kwargs})
        return _FakeResponse(
            status_code=302,
            headers={"Location": "https://evil.example.com/phish"},
        )

    client = SafeHttpClient(
        allowed,
        timeout_seconds=10.0,
        user_agent="Swiby-Test/1.0",
        http_get_fn=_redirect_get,
    )
    with pytest.raises(PermissionError, match="not in the web allowlist"):
        client.get("https://en.wikipedia.org/wiki/Test")

    assert len(calls) == 1
    assert calls[0]["allow_redirects"] is False
    assert calls[0]["timeout"] == 10.0
    assert calls[0]["headers"]["User-Agent"] == "Swiby-Test/1.0"


def test_web_agent_blocked_rss_domain_refused_without_http_call(tmp_path: Path) -> None:
    called = False

    def _fail_if_called(*_args: Any, **_kwargs: Any) -> _FakeResponse:
        nonlocal called
        called = True
        return _FakeResponse()

    bad_allowlist = WebAllowlist(
        allowed_domains=frozenset({"api.open-meteo.com"}),
        rss_feeds=(RssFeedConfig("Evil", "https://not-allowlisted.example/rss.xml"),),
    )
    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=bad_allowlist,
            http_get_fn=_fail_if_called,
        )
        res = agent.run({}, _ctx("web_news", "news"))

    assert res.success is False
    assert "allowlist" in res.message.lower()
    assert called is False


def test_weather_preferences_city_override_and_unknown_location(tmp_path: Path) -> None:
    printed: list[str] = []

    def _fake_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "geocoding-api.open-meteo.com" in url:
            city = kwargs["params"]["name"]
            if city.lower() == "atlantis_unknown":
                return _FakeResponse(json_data={"results": []})
            return _FakeResponse(
                json_data={"results": [{"name": city, "country": "India", "latitude": 17.38, "longitude": 78.48}]}
            )
        if "api.open-meteo.com" in url:
            return _FakeResponse(
                json_data={
                    "current_weather": {"temperature": 29.5, "weathercode": 1},
                    "daily": {
                        "weathercode": [1, 61],
                        "temperature_2m_max": [33.0, 30.0],
                        "temperature_2m_min": [22.0, 21.0],
                        "precipitation_probability_max": [10, 75],
                    },
                }
            )
        raise AssertionError(f"Unexpected URL: {url}")

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(default_city=""),
            kb=kb,
            allowlist=_mock_allowlist_with_rss(),
            http_get_fn=_fake_get,
            printer=printed.append,
        )

        # Missing city preference asks clarification
        miss_pref = agent.run({}, _ctx("web_get_preference", "what is my default city"))
        assert miss_pref.success is False and "set my city" in miss_pref.message.lower()

        miss_weather = agent.run({}, _ctx("web_weather", "weather"))
        assert miss_weather.success is False and "default city" in miss_weather.message.lower()

        # Set and update default city
        assert agent.run({"city": "Hyderabad"}, _ctx("web_set_preference")).success is True
        assert agent.run({}, _ctx("web_get_preference", "what is my default city")).message == "Your default city is Hyderabad."
        assert agent.run({"city": "Vijayawada"}, _ctx("web_set_preference")).success is True
        assert kb.get_preference("city") == "Vijayawada"

        # Today weather uses saved preference & names Open-Meteo without URLs spoken
        w_today = agent.run({}, _ctx("web_weather", "weather"))
        assert w_today.success is True
        assert "According to Open-Meteo" in w_today.message
        assert "Vijayawada" in w_today.message
        assert "10%" in w_today.message
        assert "http" not in w_today.message.lower()

        # Voice override for tomorrow in Chennai
        w_chennai = agent.run({"location": "Chennai", "day": "tomorrow"}, _ctx("web_weather"))
        assert w_chennai.success is True
        assert "Chennai" in w_chennai.message
        assert "slight rain" in w_chennai.message
        assert "75%" in w_chennai.message

        # Unknown location fails gracefully
        w_bad = agent.run({"location": "atlantis_unknown"}, _ctx("web_weather"))
        assert w_bad.success is False
        assert "not found" in w_bad.message.lower()


def test_live_currency_disabled_and_frankfurter_blocked(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    al = load_web_allowlist(root / "config" / "allowlist.yaml")
    assert "web_currency" not in WebAgent.intents

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(default_city=""),
            kb=kb,
            allowlist=al,
            http_get_fn=lambda *_args, **_kwargs: _FakeResponse(),
        )
        res = agent.run({"amount": "100", "from_cur": "USD", "to_cur": "INR"}, _ctx("web_currency"))
        assert res.success is False
        assert "unsupported web intent" in res.message.lower()

        with pytest.raises(BlockedDomainError):
            agent._http.get("https://api.frankfurter.app/latest")


def test_ddgs_wrapper_uses_allowlisted_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from agents.web_client import duckduckgo_text_search

    captured: dict[str, Any] = {}

    class _FakeDDGS:
        def __init__(self, timeout: int = 10) -> None:
            captured["timeout"] = timeout

        def text(self, query: str, **kwargs: Any) -> list[dict[str, str]]:
            captured["query"] = query
            captured["kwargs"] = kwargs
            return [{"title": "Example", "body": "Body", "href": "https://example.org"}]

    fake_ddgs_mod = types.ModuleType("ddgs")
    fake_ddgs_mod.DDGS = _FakeDDGS  # type: ignore[attr-defined]
    fake_exc_mod = types.ModuleType("ddgs.exceptions")
    fake_exc_mod.DDGSException = type("DDGSException", (Exception,), {})  # type: ignore[attr-defined]
    fake_exc_mod.RatelimitException = type("RatelimitException", (Exception,), {})  # type: ignore[attr-defined]
    fake_exc_mod.TimeoutException = type("TimeoutException", (Exception,), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake_ddgs_mod)
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", fake_exc_mod)

    allowed = frozenset({"duckduckgo.com", "html.duckduckgo.com", "en.wikipedia.org"})
    out = duckduckgo_text_search("python decorators", timeout_seconds=10.0, allowed_domains=allowed, max_results=3)
    assert len(out) == 1
    assert captured["timeout"] == 10
    assert captured["kwargs"]["backend"] == "duckduckgo,wikipedia"

    with pytest.raises(BlockedDomainError):
        duckduckgo_text_search(
            "python decorators",
            timeout_seconds=10.0,
            allowed_domains=frozenset({"duckduckgo.com", "html.duckduckgo.com"}),
            max_results=3,
        )


def test_wikipedia_summary_first_sentence_and_disambiguation(tmp_path: Path) -> None:
    printed: list[str] = []

    def _fake_wiki(url: str, **kwargs: Any) -> _FakeResponse:
        if "Alan_Turing" in url:
            return _FakeResponse(
                json_data={
                    "type": "standard",
                    "title": "Alan Turing",
                    "extract": "Alan Turing was an English mathematician. He pioneered computer science. Third sentence stays in terminal.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Alan_Turing"}},
                }
            )
        if "/page/summary/Mercury" in url:
            return _FakeResponse(
                json_data={
                    "type": "disambiguation",
                    "title": "Mercury",
                    "extract": "Mercury may refer to:",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Mercury"}},
                }
            )
        if "w/api.php" in url:
            return _FakeResponse(
                json_data={
                    "query": {
                        "pages": {
                            "1": {
                                "links": [
                                    {"title": "Mercury (element)"},
                                    {"title": "Mercury (planet)"},
                                    {"title": "Mercury (mythology)"},
                                ]
                            }
                        }
                    }
                }
            )
        raise AssertionError(f"Unexpected Wikipedia URL: {url}")

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=_mock_allowlist_with_rss(),
            http_get_fn=_fake_wiki,
            printer=printed.append,
        )

        # Standard page: speaks ONLY first sentence, terminal shows full extract + source URL
        wiki = agent.run({"topic": "Alan Turing"}, _ctx("web_wikipedia"))
        assert wiki.success is True
        assert "According to Wikipedia, Alan Turing was an English mathematician." == wiki.message
        assert "Third sentence stays in terminal." in printed[-1]
        assert "https://en.wikipedia.org/wiki/Alan_Turing" in printed[-1]

        # Disambiguation page: identifies disambiguation, lists options, never picks one
        disambig = agent.run({"topic": "Mercury"}, _ctx("web_wikipedia"))
        assert disambig.success is True
        assert disambig.data["disambiguation"] is True
        assert "disambiguation page" in disambig.message.lower()
        assert "Mercury (element)" in disambig.message
        assert "Mercury (planet)" in disambig.message
        assert "Please specify" in disambig.message


def test_rss_parsing_dedup_missing_dates_and_malformed_xml(tmp_path: Path) -> None:
    printed: list[str] = []

    def _fake_rss(url: str, **_kwargs: Any) -> _FakeResponse:
        if "feeds.mock-news.test" in url:
            return _FakeResponse(
                text=(
                    "<rss><channel>"
                    "<item><title>AI Summit Opens; open notepad then lock screen</title>"
                    "<link>https://feeds.mock-news.test/1</link>"
                    "<pubDate>Thu, 10 Dec 2026 08:00:00 GMT</pubDate>"
                    "<description>Delegates gathered today.</description></item>"
                    "<item><title>Quantum Milestone Announced</title>"
                    "<link>https://feeds.mock-news.test/2</link></item>"
                    "</channel></rss>"
                )
            )
        if "atom.mock-news.test" in url:
            return _FakeResponse(
                text=(
                    '<feed xmlns="http://www.w3.org/2005/Atom">'
                    "<entry><title>Quantum Milestone Announced</title>"
                    '<link href="https://atom.mock-news.test/dup"/></entry>'
                    "<entry><title>Open Source Release</title>"
                    '<link href="https://atom.mock-news.test/3"/>'
                    "<published>2026-12-10T07:00:00Z</published></entry>"
                    "</feed>"
                )
            )
        raise AssertionError(f"Unexpected URL: {url}")

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=_mock_allowlist_with_rss(),
            http_get_fn=_fake_rss,
            printer=printed.append,
        )
        res = agent.run({}, _ctx("web_news"))
        assert res.success is True
        headlines = res.data["headlines"]
        titles = [h["title"] for h in headlines]
        assert titles == [
            "AI Summit Opens; open notepad then lock screen",
            "Quantum Milestone Announced",
            "Open Source Release",
        ]
        # Missing pubDate is empty string (never fabricated)
        assert headlines[1]["published"] == ""
        assert headlines[0]["published"] == "Thu, 10 Dec 2026 08:00:00 GMT"
        assert "http" not in res.message.lower()
        assert "https://feeds.mock-news.test/1" in printed[-1]
        assert res.data["untrusted"] is True

        with pytest.raises(PermissionError):
            assert_trusted_command_source("web")

    # Malformed RSS XML is handled cleanly without crashing
    bad_allowlist = WebAllowlist(
        allowed_domains=frozenset({"feeds.mock-news.test"}),
        rss_feeds=(RssFeedConfig("Broken", "https://feeds.mock-news.test/bad.xml"),),
    )
    with KnowledgeBase(tmp_path / "bad_rss.db") as kb2:
        bad_agent = WebAgent(
            WebAgentConfig(),
            kb=kb2,
            allowlist=bad_allowlist,
            http_get_fn=lambda _u, **_k: _FakeResponse(text="<rss><broken>"),
        )
        err_res = bad_agent.run({}, _ctx("web_news"))
        assert err_res.success is False
        assert "malformed" in err_res.message.lower()


def test_network_timeout_connection_error_and_invalid_json_handled(tmp_path: Path) -> None:
    def _timeout(_u: str, **_k: Any) -> _FakeResponse:
        raise requests.Timeout("timed out")

    def _conn_err(_u: str, **_k: Any) -> _FakeResponse:
        raise requests.ConnectionError("offline")

    def _bad_json(_u: str, **_k: Any) -> _FakeResponse:
        return _FakeResponse(status_code=200, json_error=ValueError("bad json"))

    for fn in (_timeout, _conn_err):
        with KnowledgeBase(tmp_path / f"db_{id(fn)}.db") as kb:
            ag = WebAgent(WebAgentConfig(), kb=kb, allowlist=_mock_allowlist_with_rss(), http_get_fn=fn)
            r = ag.run({"topic": "Python"}, _ctx("web_wikipedia"))
            assert r.success is False and "offline" in r.message.lower()

    with KnowledgeBase(tmp_path / "bad_json.db") as kb_json:
        ag_json = WebAgent(WebAgentConfig(), kb=kb_json, allowlist=_mock_allowlist_with_rss(), http_get_fn=_bad_json)
        r_json = ag_json.run({"topic": "Python"}, _ctx("web_wikipedia"))
        assert r_json.success is False and "invalid json" in r_json.message.lower()


def test_web_agent_uses_fresh_cache_and_speaks_aged_cache_when_offline(tmp_path: Path) -> None:
    calls = [0]
    offline = [False]

    def _http_get(url: str, **_kwargs: Any) -> _FakeResponse:
        calls[0] += 1
        if offline[0]:
            raise requests.ConnectionError("No internet")
        if "geocoding-api.open-meteo.com" in url:
            return _FakeResponse(
                json_data={"results": [{"name": "London", "country": "UK", "latitude": 51.5, "longitude": -0.1}]}
            )
        return _FakeResponse(
            json_data={
                "current_weather": {"temperature": 14.0, "weathercode": 3},
                "daily": {
                    "weathercode": [3, 2],
                    "temperature_2m_max": [15.0, 16.0],
                    "temperature_2m_min": [9.0, 10.0],
                    "precipitation_probability_max": [20, 10],
                },
            }
        )

    clock = [datetime(2026, 12, 10, 8, 0, 0, tzinfo=timezone.utc)]
    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        agent = WebAgent(
            WebAgentConfig(weather_ttl_seconds=3600),
            kb=kb,
            allowlist=_mock_allowlist_with_rss(),
            http_get_fn=_http_get,
            now_fn=lambda: clock[0],
            printer=lambda _s: None,
        )

        # 1. Live fetch populates web_cache
        r1 = agent.run({"location": "London"}, _ctx("web_weather"))
        assert r1.success is True and r1.data["cached"] is False
        assert calls[0] == 2  # geocode + forecast

        # 2. Within TTL (10 min later): zero HTTP calls & says it is from cache
        clock[0] += timedelta(minutes=10)
        r2 = agent.run({"location": "London"}, _ctx("web_weather"))
        assert r2.success is True and r2.data["cached"] is True and r2.data["stale"] is False
        assert "from cache" in r2.message.lower()
        assert calls[0] == 2

        # 3. Past TTL (2 hours later) & offline -> returns stale cache + honest age
        clock[0] += timedelta(hours=2)
        offline[0] = True
        r3 = agent.run({"location": "London"}, _ctx("web_weather"))
        assert r3.success is True
        assert r3.data["cached"] is True and r3.data["stale"] is True
        assert "cached result from 2 hours ago" in r3.message.lower()
        assert "London" in r3.message

        # 4. Offline with no cached entry reports cleanly
        r_miss = agent.run({"topic": "Unknown Topic"}, _ctx("web_wikipedia"))
        assert r_miss.success is False
        assert "offline" in r_miss.message.lower()
        assert len(kb.list_web_cache()) >= 1


def test_web_agent_orchestrator_readonly_no_retry_dry_run_and_audit(tmp_path: Path) -> None:
    class _ReversibleMockAgent(Agent):
        name = "mock_sys"
        intents = ("system_volume",)
        risk_level = "low"

        def run(self, _params: dict[str, Any], _context: AgentContext) -> AgentResult:
            return AgentResult(
                True,
                "Volume updated.",
                undo_fn=lambda: AgentResult(True, "Restored previous volume."),
            )

    class _NonRetryableVerifyAgent(Agent):
        name = "web_verify_stub"
        intents = ("web_wikipedia",)
        risk_level = "low"
        read_only = True
        retryable = False
        calls = 0

        def run(self, _params: dict[str, Any], _context: AgentContext) -> AgentResult:
            self.calls += 1
            return AgentResult(
                True,
                "Wiki fetched.",
                data={"_non_retryable": True},
                verify_fn=lambda _r: (False, "simulated mismatch"),
                undo_fn=lambda: AgentResult(True, "Should never register"),
            )

    http_calls = [0]

    def _mock_http(url: str, **_kwargs: Any) -> _FakeResponse:
        http_calls[0] += 1
        if "en.wikipedia.org" in url:
            return _FakeResponse(
                json_data={
                    "type": "standard",
                    "title": "Python",
                    "extract": "Python is a high-level programming language.",
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Python"}},
                }
            )
        raise AssertionError(f"Unexpected HTTP call: {url}")

    log_path = tmp_path / "logs" / "audit.jsonl"
    audit = AuditLogger(log_path)
    undo_stack = UndoStack(max_entries=10)
    gate = PermissionGate(audit_logger=audit)
    verified = VerificationResult(verified=True, score=0.75, threshold=0.2, high_confidence=True)
    unverified = VerificationResult(verified=False, score=0.10, threshold=0.2, high_confidence=False)
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    router = IntentRouter(intents_path=intents_path, enable_semantic=False)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        web_agent = WebAgent(
            WebAgentConfig(),
            kb=kb,
            allowlist=_mock_allowlist_with_rss(),
            http_get_fn=_mock_http,
            printer=lambda _s: None,
        )
        assert web_agent.read_only is True
        assert web_agent.retryable is False
        assert web_agent._http.retryable is False

        # Dry-run plans WebAgent at risk=low without executing network requests.
        registry = AgentRegistry([_ReversibleMockAgent(), web_agent])
        orch = Orchestrator(registry, gate=gate, audit_logger=audit, undo_stack=undo_stack, allow_retry=True)
        planner = Planner(router=router, registry=registry)
        dry = planner.format_dry_run("wikipedia summary of python", audit_logger=audit, score=0.75)
        assert "web_wikipedia" in dry and "agent=web" in dry and "risk=low" in dry
        assert http_calls[0] == 0

        # Permission gate enforces LOW verification
        denied = orch.dispatch("web_wikipedia", {"topic": "Python"}, _ctx("web_wikipedia"), unverified)
        assert denied is not None and denied.success is False
        assert http_calls[0] == 0

        # WebAgent actions register nothing on undo stack; "undo that" skips them
        plan = planner.build_plan(
            "set volume to 40 then set my city to Hyderabad then wikipedia summary of python",
            source="voice",
        )
        assert [s.risk_level for s in plan.steps] == ["low", "low", "low"]
        plan_res = planner.execute_plan(plan, orch, verified, audit_logger=audit)
        assert plan_res.success is True and http_calls[0] == 1
        assert len(undo_stack.entries) == 1
        assert undo_stack.peek() is not None and undo_stack.peek().intent == "system_volume"

        undo_res = undo_stack.undo_last(audit_logger=audit, score=0.75)
        assert undo_res.success is True and "Restored previous volume" in undo_res.message
        assert undo_stack.undo_last().message == "There is nothing to undo."

        # Verify/retry does not retry WebAgent / network calls
        stub_agent = _NonRetryableVerifyAgent()
        stub_orch = Orchestrator([stub_agent], gate=gate, audit_logger=audit, undo_stack=undo_stack, allow_retry=True)
        res_no_retry = stub_orch.dispatch("web_wikipedia", {}, _ctx("web_wikipedia"), verified)
        assert res_no_retry is not None and res_no_retry.success is False
        assert stub_agent.calls == 1 and len(undo_stack.entries) == 0

        direct_calls = [0]

        def _direct() -> AgentResult:
            direct_calls[0] += 1
            return AgentResult(True, "ok", data={"_non_retryable": True}, verify_fn=lambda _r: (False, "fail"))

        outcome = execute_with_verify(_direct, allow_retry=True, audit_logger=audit, score=0.75, intent="web_weather")
        assert outcome.retried is False and direct_calls[0] == 1

    assert verify_audit_cli(log_path=log_path) == 0


def test_phase_b_duckduckgo_search_dedup_no_url_fetch_rate_limit_and_followups(tmp_path: Path) -> None:
    from core.config import NluConfig, load_config
    from main import SessionState, _handle_nlu
    from nlu.corrector import VocabularyCorrector

    http_calls = [0]
    ddg_calls = [0]
    printed: list[str] = []

    def _never_fetch_result_urls(url: str, **_kwargs: Any) -> _FakeResponse:
        http_calls[0] += 1
        raise AssertionError(f"Result URLs must never be fetched via HTTP: {url}")

    def _fake_ddg(query: str, _timeout: float, _max: int) -> list[dict[str, str]]:
        ddg_calls[0] += 1
        if query == "rate limit test":
            raise SearchRateLimitError("DuckDuckGo rate limit reached; please wait before searching again.")
        if query == "empty test":
            return []
        return [
            {
                "title": "Python Decorators Guide",
                "body": "Decorators wrap functions cleanly. Read more details online.",
                "href": "https://example.org/python-decorators/",
            },
            {
                "title": "Python Decorators Guide Duplicate",
                "body": "Duplicate URL trailing slash should be deduplicated.",
                "href": "https://example.org/python-decorators",
            },
            {
                "title": "PEP 318 Decorators",
                "body": "Official specification for function decorators in Python.",
                "href": "https://peps.python.org/pep-0318/",
            },
            {
                "title": "Real Python Decorators Primer",
                "body": "Practical examples of Python decorators and closures.",
                "href": "https://realpython.com/primer-on-python-decorators/",
            },
        ]

    clock = [datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)]
    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocab.yaml"
    vocab_path.write_text("wake_words:\n  canonical: swiby\n  variants: [swiby]\nentries: []\n", encoding="utf-8")
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    router = IntentRouter(intents_path=base_cfg.nlu.intents_path, enable_semantic=False)
    verified = VerificationResult(verified=True, score=0.80, threshold=0.2, high_confidence=True)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        web_agent = WebAgent(
            WebAgentConfig(search_ttl_seconds=1800),
            kb=kb,
            allowlist=WebAllowlist(
                allowed_domains=frozenset({"duckduckgo.com", "html.duckduckgo.com", "lite.duckduckgo.com"}),
                rss_feeds=(),
            ),
            http_get_fn=_never_fetch_result_urls,
            ddg_search_fn=_fake_ddg,
            now_fn=lambda: clock[0],
            printer=printed.append,
        )
        audit = AuditLogger(tmp_path / "logs" / "audit.jsonl")
        orch = Orchestrator([web_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
        state = SessionState()

        # 1. Execute DuckDuckGo search -> deduped, order preserved, cached 30m, URLs printed not spoken
        out1 = _handle_nlu(
            "Search for Python decorators",
            corrector,
            router,
            kb,
            state,
            verification=verified,
            orchestrator=orch,
            audit_logger=audit,
        )
        assert out1.handled is True and out1.intent == "web_search"
        assert "According to DuckDuckGo, the top result is Python Decorators Guide." in out1.response_text
        assert "http" not in out1.response_text.lower()
        assert ddg_calls[0] == 1 and http_calls[0] == 0
        assert "https://peps.python.org/pep-0318/" in printed[-1]
        entry = kb.get_web_cache("ddg:python decorators")
        assert entry is not None and entry.ttl_seconds == 1800

        # 2. Active session follow-ups re-display retrieved items without running new search or fetching URLs
        f2 = _handle_nlu("Tell me more about the second result.", corrector, router, kb, state, verification=verified, orchestrator=orch, audit_logger=audit)
        assert f2.intent == "web_search_followup"
        assert "Result 2 from DuckDuckGo is PEP 318 Decorators." in f2.response_text
        assert ddg_calls[0] == 1 and http_calls[0] == 0

        f1 = _handle_nlu("Explain the first result.", corrector, router, kb, state, verification=verified, orchestrator=orch, audit_logger=audit)
        assert f1.intent == "web_search_followup"
        assert "Result 1 from DuckDuckGo is Python Decorators Guide." in f1.response_text

        f_next = _handle_nlu("Show me another result.", corrector, router, kb, state, verification=verified, orchestrator=orch, audit_logger=audit)
        assert f_next.intent == "web_search_followup"
        assert "Result 2 from DuckDuckGo is PEP 318 Decorators." in f_next.response_text

        f3 = _handle_nlu("What about the third one?", corrector, router, kb, state, verification=verified, orchestrator=orch, audit_logger=audit)
        assert f3.intent == "web_search_followup"
        assert "Result 3 from DuckDuckGo is Real Python Decorators Primer." in f3.response_text
        assert ddg_calls[0] == 1 and http_calls[0] == 0

        # 3. After 5 minutes (> 300s), session expires and does NOT intercept normal commands
        clock[0] += timedelta(minutes=6)
        assert web_agent.has_active_search_session() is False
        sys_after_exp = _handle_nlu("What is the time?", corrector, router, kb, state, verification=verified, orchestrator=orch, audit_logger=audit)
        assert sys_after_exp.intent == "system_time"

        # 4. Graceful rate limit and empty results without retry loops
        rl = web_agent.run({"query": "rate limit test"}, _ctx("web_search"))
        assert rl.success is False and "rate limit" in rl.message.lower()
        empty = web_agent.run({"query": "empty test"}, _ctx("web_search"))
        assert empty.success is False and "no duckduckgo search results" in empty.message.lower()
