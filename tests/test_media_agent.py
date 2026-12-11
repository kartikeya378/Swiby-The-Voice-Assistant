"""Unit tests for MediaAgent, allowlisted YouTube/YouTube Music URLs, multi-part planning, and routing safety."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agents.media_agent import (
    VK_MEDIA_NEXT_TRACK,
    VK_MEDIA_PLAY_PAUSE,
    VK_MEDIA_PREV_TRACK,
    VK_MEDIA_STOP,
    MediaActions,
    MediaAgent,
    MediaAllowlist,
    MediaAppTarget,
    TrackedMediaWindow,
    _resolve_chrome_proxy_exe,
    build_allowlisted_search_url,
    load_media_allowlist,
)
from agents.media_resolver import (
    VideoResolver,
    YouTubeDataApiV3Provider,
    YtDlpProvider,
    build_allowlisted_watch_url,
    is_valid_video_id,
)
from orchestrator.context import ContextMemory
from agents.productivity_agent import ProductivityAgent
from agents.system_agent import (
    AllowlistedApp,
    FileSearchConfig,
    SystemActions,
    SystemAgent,
    SystemAllowlist,
)
from agents.web_agent import WebAgent
from agents.knowledge_agent import KnowledgeAgent
from core.config import MediaAgentConfig, NluConfig, ProductivityConfig, SystemAgentConfig, load_config
from kb.store import KnowledgeBase
from main import SessionState, _handle_nlu
from nlu.corrector import VocabularyCorrector, clean_command_fillers_and_duplicates
from nlu.router import IntentRouter
from orchestrator.base import AgentContext, AgentResult
from orchestrator.gate import Orchestrator, PermissionGate
from orchestrator.planner import Planner, split_command_clauses
from orchestrator.undo import UndoStack
from security.audit import AuditLogger, verify_audit_log
from security.speaker_id import VerificationResult

_REPO_ROOT = Path(__file__).resolve().parent.parent
_HIGH_VER = VerificationResult(verified=True, score=0.85, threshold=0.20, high_confidence=True)
_LOW_VER = VerificationResult(verified=True, score=0.25, threshold=0.20, high_confidence=False)


def _ctx(intent: str, transcript: str = "") -> AgentContext:
    return AgentContext(
        speaker_score=0.85,
        high_confidence=True,
        raw_transcript=transcript,
        normalized_transcript=transcript,
        intent=intent,
    )


def _router() -> IntentRouter:
    return IntentRouter(
        intents_path=_REPO_ROOT / "config" / "intents.yaml",
        enable_semantic=False,
    )


def _corrector(tmp_path: Path) -> VocabularyCorrector:
    vocab = tmp_path / "vocab.yaml"
    vocab.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby, swee-bee, dooby]\nentries: []\n",
        encoding="utf-8",
    )
    return VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )


class _MockProvider:
    """In-memory mock VideoResolverProvider avoiding live network traffic during unit tests."""

    name = "mock_provider"

    def __init__(self, entries_fn=None) -> None:
        self._entries_fn = entries_fn or (lambda _q: [])
        self.calls: list[str] = []

    def search_raw(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 10.0,
    ) -> list[dict[str, Any]]:
        _ = max_results, timeout_s
        self.calls.append(query)
        return list(self._entries_fn(query))


def _make_media_harness(
    tmp_path: Path,
    *,
    window_ok: bool = True,
    resolver: VideoResolver | None = None,
    entries_fn=None,
    context_memory: ContextMemory | None = None,
    clock_fn=None,
    replace_previous_window: bool = True,
    single_playback: bool = True,
    close_untracked_matches: bool = True,
) -> tuple[MediaAgent, dict[str, Any], list[str]]:
    state: dict[str, Any] = {
        "keys": [],
        "opened_urls": [],
        "opened_cmds": [],
        "closed_hwnds": [],
        "events": [],
        "untracked_windows": [],
        "still_open_hwnds": set(),
        "volume": 50,
        "muted": False,
        "window_ok": window_ok,
        "existing_hwnds": {10, 20},
    }
    printed: list[str] = []

    class _FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

    def _fake_popen(argv: list[str]) -> _FakeProc:
        state["opened_cmds"].append(list(argv))
        last = argv[-1]
        url = last.split("--app=", 1)[1] if last.startswith("--app=") else last
        state["opened_urls"].append(url)
        state["events"].append(f"popen:{url}")
        return _FakeProc(100 + len(state["opened_cmds"]))

    def _fake_shortcut(svc: str) -> MediaAppTarget | None:
        if svc in {"youtube", "youtube_music"}:
            aid = (
                "cinhimbnkkaeohfgghhklpknlkffjgod"
                if svc == "youtube_music"
                else "agimnkijcaahngcdmfeangaknmldooml"
            )
            return MediaAppTarget(
                service=svc,
                exe_path=Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                fixed_args=("--profile-directory=Default",),
                app_id=aid,
            )
        return None

    def _fake_close_wait(
        wins: list[TrackedMediaWindow],
        _wait_s: float = 2.0,
    ) -> tuple[list[TrackedMediaWindow], list[TrackedMediaWindow]]:
        closed: list[TrackedMediaWindow] = []
        still_open: list[TrackedMediaWindow] = []
        for w in wins:
            state["events"].append(f"wm_close:{w.hwnd}")
            if w.hwnd in state["still_open_hwnds"]:
                still_open.append(w)
            else:
                state["closed_hwnds"].append(w.hwnd)
                state["untracked_windows"] = [
                    u for u in state["untracked_windows"] if u.hwnd != w.hwnd
                ]
                closed.append(w)
        return closed, still_open

    actions = MediaActions(
        send_key_fn=lambda vk: state["keys"].append(vk),
        open_target_fn=lambda url: state["opened_urls"].append(url),
        popen_fn=_fake_popen,
        find_shortcut_fn=_fake_shortcut,
        snapshot_windows_fn=lambda: set(state["existing_hwnds"]),
        track_windows_fn=lambda proc, svc, target, _b, _t=5.0: [
            TrackedMediaWindow(
                service=svc,
                hwnd=5000 + int(proc.pid),
                pid=int(proc.pid),
                exe_name=target.exe_path.name,
                app_id=target.app_id,
            )
        ],
        find_untracked_windows_fn=lambda svc, _t=None, exclude=None: [
            w
            for w in state["untracked_windows"]
            if w.service == svc and (not exclude or w.hwnd not in exclude)
        ],
        close_hwnds_and_wait_fn=_fake_close_wait,
        verify_window_fn=lambda _svc: bool(state["window_ok"]),
        get_volume_fn=lambda: int(state["volume"]),
        set_volume_fn=lambda v: state.__setitem__("volume", max(0, min(100, int(v)))) or int(state["volume"]),
        get_mute_fn=lambda: bool(state["muted"]),
        set_mute_fn=lambda m: state.__setitem__("muted", bool(m)) or bool(state["muted"]),
    )
    cfg = MediaAgentConfig(
        allowlist_path=_REPO_ROOT / "config" / "allowlist.yaml",
        default_volume_step=10,
        replace_previous_window=replace_previous_window,
        single_playback=single_playback,
        close_untracked_matches=close_untracked_matches,
    )
    allowlist = load_media_allowlist(cfg.allowlist_path)
    active_resolver = (
        resolver
        if resolver is not None
        else VideoResolver(
            cfg,
            allowed_hosts=allowlist.allowed_url_hosts,
            allowed_schemes=allowlist.allowed_uri_schemes,
            watch_templates=allowlist.watch_templates,
            provider=_MockProvider(entries_fn),
        )
    )
    agent = MediaAgent(
        cfg,
        allowlist=allowlist,
        actions=actions,
        printer=printed.append,
        resolver=active_resolver,
        context_memory=context_memory,
        clock_fn=clock_fn,
    )
    return agent, state, printed


def test_media_allowlist_has_only_youtube_music_spotify_and_blocks_others() -> None:
    al = load_media_allowlist(_REPO_ROOT / "config" / "allowlist.yaml")
    assert al.allowed_url_hosts == frozenset(
        {"www.youtube.com", "music.youtube.com", "open.spotify.com"}
    )

    url_ytm = build_allowlisted_search_url("youtube_music", "lo-fi beats & chill", al)
    assert url_ytm == "https://music.youtube.com/search?q=lo-fi+beats+%26+chill"

    url_yt = build_allowlisted_search_url("youtube", "Rock and Roll", al)
    assert url_yt == "https://www.youtube.com/results?search_query=Rock+and+Roll"

    url_sp = build_allowlisted_search_url("spotify", "lo-fi", al)
    assert url_sp == "https://open.spotify.com/search/lo-fi"

    with pytest.raises(ValueError, match="not allowlisted"):
        build_allowlisted_search_url("apple_music", "lo-fi", al)

    bad_host_al = MediaAllowlist(
        allowed_url_hosts=frozenset({"www.youtube.com"}),
        allowed_uri_schemes=frozenset({"https"}),
        search_templates={"evil": "https://evil.example.com/?q={query}"},
    )
    with pytest.raises(PermissionError, match="not allowlisted"):
        build_allowlisted_search_url("evil", "test", bad_host_al)


def test_media_keys_volume_youtube_search_verify_and_terminal_output(tmp_path: Path) -> None:
    agent, state, printed = _make_media_harness(tmp_path)

    assert agent.risk_level == "medium"

    r_play = agent.run({}, _ctx("media_play", "play"))
    assert r_play.success is True and state["keys"][-1] == VK_MEDIA_PLAY_PAUSE

    r_pause = agent.run({}, _ctx("media_pause", "pause"))
    assert r_pause.success is True and state["keys"][-1] == VK_MEDIA_PLAY_PAUSE

    r_stop = agent.run({"action": "stop"}, _ctx("media_pause", "stop"))
    assert r_stop.success is True and state["keys"][-1] == VK_MEDIA_STOP

    r_next = agent.run({}, _ctx("media_next", "next track"))
    assert r_next.success is True and state["keys"][-1] == VK_MEDIA_NEXT_TRACK

    r_prev = agent.run({}, _ctx("media_previous", "previous track"))
    assert r_prev.success is True and state["keys"][-1] == VK_MEDIA_PREV_TRACK

    r_vol = agent.run({"direction": "up"}, _ctx("media_volume", "media volume up"))
    assert r_vol.success is True and state["volume"] == 60
    assert r_vol.verify_fn is not None and r_vol.verify_fn(r_vol)[0] is True

    r_mute = agent.run({"action": "mute"}, _ctx("media_volume", "mute media"))
    assert r_mute.success is True and state["muted"] is True

    # When resolver picks no candidate, play falls back honestly to allowlisted search results.
    r_ytm = agent.run({"query": "lo-fi"}, _ctx("media_play_youtube_music", "play lo-fi on youtube music"))
    assert r_ytm.success is True
    assert state["opened_urls"][-1] == "https://music.youtube.com/search?q=lo-fi"
    assert "http" not in r_ytm.message.lower()
    assert r_ytm.message == "I couldn't pick a video, so I opened the search results."
    assert "https://music.youtube.com/search?q=lo-fi" in printed[-1]
    assert r_ytm.data.get("_non_retryable") is True
    assert r_ytm.verify_fn is not None and r_ytm.verify_fn(r_ytm)[0] is True

    r_yt = agent.run({"query": "relaxing music"}, _ctx("media_play_youtube", "play relaxing music on youtube"))
    assert r_yt.success is True
    assert state["opened_urls"][-1] == "https://www.youtube.com/results?search_query=relaxing+music"
    assert r_yt.message == "I couldn't pick a video, so I opened the search results."
    assert "http" not in r_yt.message.lower()

    # Window verification fails honestly if target window does not appear.
    state["window_ok"] = False
    assert r_yt.verify_fn is not None
    ok_win, reason = r_yt.verify_fn(r_yt)
    assert ok_win is False and "Could not verify YouTube window" in reason


def test_media_medium_risk_gate_undo_followups_dry_run_and_audit(tmp_path: Path) -> None:
    media_agent, state, _ = _make_media_harness(tmp_path)
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={
                "youtube music": AllowlistedApp(
                    key="youtube music",
                    aliases=("youtube music",),
                    uri="https://music.youtube.com",
                    source="desktop",
                )
            },
            file_search=FileSearchConfig(directories=(), max_results=5, max_depth=3),
            screenshots_dir=tmp_path / "shots",
        ),
        actions=SystemActions(
            open_app_fn=lambda a: f"Opened {a.key}.",
            is_app_running_fn=lambda _a: True,
            get_volume_fn=lambda: int(state["volume"]),
            set_volume_fn=lambda v: state.__setitem__("volume", max(0, min(100, int(v)))) or int(state["volume"]),
        ),
    )

    audit = AuditLogger(tmp_path / "audit.jsonl")
    undo_stack = UndoStack(max_entries=10)
    orch = Orchestrator([sys_agent, media_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit, undo_stack=undo_stack)
    router = _router()
    corrector = _corrector(tmp_path)
    session = SessionState(undo_stack=undo_stack)
    planner = Planner(router=router, registry=orch.registry)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        # Low-confidence voice verification is denied for medium-risk media controls.
        denied = _handle_nlu("pause", corrector, router, kb, session, orchestrator=orch, verification=_LOW_VER, audit_logger=audit)
        assert "High-confidence voice match required" in denied.response_text
        assert state["keys"] == []

        # Dry-run shows multi-step plan without dispatching keys or opening URLs.
        dry = _handle_nlu(
            "what would you do if i said open YouTube Music then search for lo-fi",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert "media_search_youtube_music" in dry.response_text
        assert "risk=medium" in dry.response_text
        assert state["keys"] == [] and state["opened_urls"] == []

        # Pause -> Undo resumes playback.
        _handle_nlu("pause", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert len(state["keys"]) == 1
        undo_res = _handle_nlu("undo that", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert "Resumed" in undo_res.response_text
        assert len(state["keys"]) == 2

        # Media volume up -> Undo restores 50%.
        _handle_nlu("media volume up", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["volume"] == 60
        undo_vol = _handle_nlu("undo that", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert "50" in undo_vol.response_text and state["volume"] == 50

        # Context follow-ups after a media turn: "next", "louder", "pause it".
        _handle_nlu("play lo-fi on YouTube Music", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        keys_before = len(state["keys"])
        _handle_nlu("next", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["keys"][-1] == VK_MEDIA_NEXT_TRACK and len(state["keys"]) == keys_before + 1

        _handle_nlu("louder", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["volume"] == 60

        _handle_nlu("pause it", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["keys"][-1] == VK_MEDIA_PLAY_PAUSE

    assert verify_audit_log(audit.path).valid is True


@pytest.mark.parametrize(
    ("phrase", "expected_intents"),
    [
        ("open YouTube Music then search for lo-fi", ["media_search_youtube_music"]),
        ("open YouTube and play relaxing music", ["media_play_youtube"]),
        ("open notepad and set a timer for five minutes", ["system_open_app", "productivity_timer"]),
        ("open notepad then set a timer for five minutes", ["system_open_app", "productivity_timer"]),
        ("open open YouTube", ["system_open_app"]),
        ("hey please open open YouTube Music", ["system_open_app"]),
        ("Okay, open YouTube", ["system_open_app"]),
        ("Now, pause it", ["media_pause"]),
        ("Now, stop it", ["media_pause"]),
        ("All set, pause playback", ["media_pause"]),
        ("Now open YouTube and search trailer to sound", ["media_search_youtube"]),
        ("open YouTube Music and play jazz classics", ["media_play_youtube_music"]),
        ("open YouTube and search jazz on YouTube Music", ["system_open_app", "media_search_youtube_music"]),
        ("open YouTube after that pause playback", ["system_open_app", "media_pause"]),
        ("set volume to 40, then play lo-fi on YouTube Music", ["system_volume", "media_play_youtube_music"]),
        ("open Chrome then search for Python decorators", ["system_open_app", "web_search"]),
        ("play lo-fi on YouTube Music then next track", ["media_play_youtube_music", "media_next"]),
        ("mute and pause music", ["system_volume", "media_pause"]),
        ("play Rock and Roll on YouTube Music", ["media_play_youtube_music"]),
        ("play Now or Never on YouTube Music", ["media_play_youtube_music"]),
        ("play So What on YouTube", ["media_play_youtube"]),
        ("compare Python and Rust", ["web_compare"]),
    ],
)
def test_compound_commands_filler_stripping_and_and_ambiguity(
    tmp_path: Path,
    phrase: str,
    expected_intents: list[str],
) -> None:
    router = _router()
    media_agent, _, _ = _make_media_harness(tmp_path)
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(apps={}, file_search=FileSearchConfig((), 5, 3), screenshots_dir=tmp_path),
    )
    with KnowledgeBase(tmp_path / "web.db") as kb:
        prod_agent = ProductivityAgent(kb, ProductivityConfig())
        web_agent = WebAgent(load_config(_REPO_ROOT / "config" / "settings.yaml").web, kb)
        orch = Orchestrator(
            [sys_agent, media_agent, prod_agent, web_agent],
            gate=PermissionGate(),
        )
        planner = Planner(router=router, registry=orch.registry)
        plan = planner.build_plan(phrase, source="voice")
        assert [s.intent for s in plan.steps] == expected_intents

    if phrase == "play Rock and Roll on YouTube Music":
        assert plan.steps[0].params.get("query") == "Rock and Roll"
    if phrase == "play Now or Never on YouTube Music":
        assert plan.steps[0].params.get("query") == "Now or Never"
    if phrase == "play So What on YouTube":
        assert plan.steps[0].params.get("query") == "So What"
    if phrase == "open open YouTube":
        assert clean_command_fillers_and_duplicates(phrase) == "open YouTube"
        assert plan.steps[0].params.get("app") == "YouTube"


def test_compound_plan_stops_and_asks_if_open_app_verify_fails(tmp_path: Path) -> None:
    router = _router()
    media_agent, state, _ = _make_media_harness(tmp_path)
    app_running = [False]
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={
                "youtube": AllowlistedApp(
                    key="youtube",
                    aliases=("youtube",),
                    uri="https://www.youtube.com",
                    source="desktop",
                ),
                "youtube music": AllowlistedApp(
                    key="youtube music",
                    aliases=("youtube music",),
                    uri="https://music.youtube.com",
                    source="desktop",
                ),
            },
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(
            open_app_fn=lambda a: f"Opened {a.key}.",
            is_app_running_fn=lambda _a: bool(app_running[0]),
        ),
    )
    audit = AuditLogger(tmp_path / "audit.jsonl")
    orch = Orchestrator([sys_agent, media_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
    planner = Planner(router=router, registry=orch.registry)
    session = SessionState()
    corrector = _corrector(tmp_path)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        # Different apps ("open YouTube and search for lo-fi on YouTube Music") keep 2 steps;
        # Step 1 verification fails -> Step 2 (search URL) MUST NOT run yet; asks user to continue.
        res_fail = _handle_nlu(
            "open YouTube and search for lo-fi on YouTube Music",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert "failed" in res_fail.response_text.lower()
        assert "should i continue" in res_fail.response_text.lower()
        assert state["opened_urls"] == []

        # User declines -> aborts without opening URL.
        abort = _handle_nlu(
            "no",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert "stopped" in abort.response_text.lower()
        assert state["opened_urls"] == []

        # When Step 1 verifies OK, Step 2 proceeds cleanly.
        app_running[0] = True
        res_ok = _handle_nlu(
            "open YouTube and search for lo-fi on YouTube Music",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert "music.youtube.com/search?q=lo-fi" in state["opened_urls"][-1]
        assert "Opened youtube." in res_ok.response_text

    assert verify_audit_log(audit.path).valid is True


@pytest.mark.parametrize(
    "non_media_phrase",
    [
        "open chrome",
        "open notepad",
        "open calculator",
        "open YouTube",
        "open YouTube Music",
        "close chrome",
        "stop notepad",
        "stop the browser",
        "quit calculator",
        "volume up",
        "volume down",
        "turn the volume up",
        "set volume to 50",
        "mute",
        "unmute",
        "brightness up",
        "set brightness to 70",
        "take a screenshot",
        "system status",
        "what time is it",
        "lock screen",
        "set a timer for 5 minutes",
        "remind me to take a break in 10 minutes",
        "take a note: call dentist",
        "list my notes",
        "show my todo list",
        "add buy milk to my todo list",
        "remember that my bike key is on the desk",
        "what do you know about sqlite",
        "list what you remember",
        "weather in Hyderabad tomorrow",
        "search for Python decorators",
        "bye",
        "undo that",
        "list routines",
    ],
)
def test_routing_safety_35_existing_phrases_never_route_to_media_agent(non_media_phrase: str) -> None:
    router = _router()
    match = router.match(non_media_phrase)
    assert match is not None
    assert match.intent not in MediaAgent.intents, (
        f"Regression: '{non_media_phrase}' mistakenly routed to MediaAgent intent '{match.intent}'"
    )


def test_default_open_target_uses_os_startfile_and_voice_glitches_handled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agents import media_agent as ma_mod

    started: list[str] = []
    monkeypatch.setattr(ma_mod.os, "startfile", lambda url: started.append(url), raising=False)

    ma_mod._default_open_target("https://music.youtube.com/watch?v=dQw4w9WgXcQ")
    assert started == ["https://music.youtube.com/watch?v=dQw4w9WgXcQ"]

    # Verify live-log glitches fixed: "Now, pause it.", "Now, stop it.", two-turn YouTube Music follow-up.
    router = _router()
    assert split_command_clauses("Now, pause it.", router=router) == ["pause it"]
    assert split_command_clauses("Now, stop it.", router=router) == ["stop it"]

    media_agent, state, _ = _make_media_harness(tmp_path)
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={
                "youtube music": AllowlistedApp(
                    key="youtube music",
                    aliases=("youtube music",),
                    uri="https://music.youtube.com",
                    source="desktop",
                )
            },
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(
            open_app_fn=lambda a: f"Opened {a.key}.",
            is_app_running_fn=lambda _a: True,
        ),
    )
    orch = Orchestrator([sys_agent, media_agent], gate=PermissionGate())
    session = SessionState()
    corrector = _corrector(tmp_path)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        _handle_nlu("open YouTube Music", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER)
        # Follow-up turn: "search for Jailer 2 theme" opens YouTube Music instead of DuckDuckGo.
        _handle_nlu("search for Jailer 2 theme", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER)
        assert state["opened_urls"][-1] == "https://music.youtube.com/search?q=Jailer+2+theme"
        # Follow-up turn: "play Ara Kalova" opens YouTube Music instead of generic VK_MEDIA_PLAY_PAUSE.
        _handle_nlu("play Ara Kalova", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER)
        assert state["opened_urls"][-1] == "https://music.youtube.com/search?q=Ara+Kalova"
        # Follow-up turn: "Now, pause it." pauses cleanly instead of Step 1 "Now" failing.
        res_pause = _handle_nlu("Now, pause it.", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER)
        assert "Paused playback" in res_pause.response_text
        assert state["keys"][-1] == VK_MEDIA_PLAY_PAUSE


def test_bugs_1_to_5_single_call_merge_fillers_pronouns_play_choice_and_dryrun(tmp_path: Path) -> None:
    router = _router()
    corrector = _corrector(tmp_path)
    media_agent, state, _ = _make_media_harness(tmp_path)
    app_opens: list[str] = []
    app_closes: list[str] = []
    running_apps: set[str] = set()
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={
                "youtube": AllowlistedApp(
                    key="youtube",
                    aliases=("youtube",),
                    uri="https://www.youtube.com",
                    source="desktop",
                ),
                "youtube music": AllowlistedApp(
                    key="youtube music",
                    aliases=("youtube music",),
                    uri="https://music.youtube.com",
                    source="desktop",
                ),
                "notepad": AllowlistedApp(
                    key="notepad",
                    aliases=("notepad",),
                    command=("notepad.exe",),
                    source="config",
                ),
            },
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(
            open_app_fn=lambda a: (running_apps.add(a.key), app_opens.append(a.key)) and f"Opened {a.key}.",
            close_app_fn=lambda a: (running_apps.discard(a.key), app_closes.append(a.key)) and 1,
            is_app_running_fn=lambda a: a.key in running_apps,
        ),
    )
    audit = AuditLogger(tmp_path / "audit.jsonl")
    orch = Orchestrator([sys_agent, media_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
    planner = Planner(router=router, registry=orch.registry)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        # BUG 1 regression: "Open YouTube and search for ..." triggers ONLY ONE open/URL call (no duplicate tab).
        sess1 = SessionState()
        _handle_nlu(
            "Open YouTube and search for python tutorial",
            corrector,
            router,
            kb,
            sess1,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert len(app_opens) + len(state["opened_urls"]) == 1
        assert app_opens == [] and len(state["opened_urls"]) == 1

        # BUG 1 + BUG 3: "Now open YouTube and search trailer to sound" strips filler & merges to 1 URL call.
        app_opens.clear()
        state["opened_urls"].clear()
        _handle_nlu(
            "Now open YouTube and search trailer to sound",
            corrector,
            router,
            kb,
            SessionState(),
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert app_opens == [] and state["opened_urls"] == ["https://www.youtube.com/results?search_query=trailer+to+sound"]

        # BUG 1: standalone "open YouTube" still routes to SystemAgent.
        app_opens.clear()
        state["opened_urls"].clear()
        _handle_nlu("open YouTube", corrector, router, kb, SessionState(), orchestrator=orch, planner=planner, verification=_HIGH_VER, audit_logger=audit)
        assert app_opens == ["youtube"] and state["opened_urls"] == []

        # BUG 4: "stop" and "stop it" NEVER close apps or map to next_track even right after "open notepad".
        sess_app = SessionState()
        _handle_nlu("open notepad", corrector, router, kb, sess_app, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        res_stop_it = _handle_nlu("stop it", corrector, router, kb, sess_app, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert "Stopped media playback" in res_stop_it.response_text
        assert state["keys"][-1] == VK_MEDIA_STOP and app_closes == []
        res_close_it = _handle_nlu("close it", corrector, router, kb, sess_app, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert "Closed notepad" in res_close_it.response_text and app_closes == ["notepad"]

        # BUG 4 + Task B: unresolved pronouns say "Which app do you mean?" instead of allowlist error.
        assert "Which app do you mean?" in sys_agent.run({"app": "it"}, _ctx("system_open_app", "open it")).message
        assert "Which app do you mean?" in sys_agent.run({"app": "that"}, _ctx("system_close_app", "close that")).message

        # BUG 4: cold "play Jailer 2 theme" builds dynamic clarification from allowlist.yaml; no VK_MEDIA_PLAY_PAUSE!
        keys_before = len(state["keys"])
        state["opened_urls"].clear()
        sess_cold = SessionState()
        r_ask = _handle_nlu("play Jailer 2 theme", corrector, router, kb, sess_cold, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert r_ask.response_text == "YouTube or YouTube Music?"
        assert len(state["keys"]) == keys_before
        r_ans = _handle_nlu("the first one", corrector, router, kb, sess_cold, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["opened_urls"][-1] == "https://www.youtube.com/results?search_query=Jailer+2+theme"
        assert "opened the search results" in r_ans.response_text

        # Second cold ask answered with "YouTube Music".
        sess_cold2 = SessionState()
        _handle_nlu("play Rock and Roll", corrector, router, kb, sess_cold2, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        _handle_nlu("YouTube Music", corrector, router, kb, sess_cold2, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["opened_urls"][-1] == "https://music.youtube.com/search?q=Rock+and+Roll"

        # BUG 2 & BUG 5: filler-only / fuzzy dry-run / exact undo & non-dry-run normal commands.
        keys_snapshot = len(state["keys"])
        urls_snapshot = len(state["opened_urls"])
        app_opens.clear()
        dry_fuzzy = router.match("Do, if I said, open YouTube Music then search for lo-fi")
        assert dry_fuzzy is not None and dry_fuzzy.intent == "plan_dry_run"
        dry_res = _handle_nlu(
            "Do, if I said, open YouTube Music then search for lo-fi",
            corrector,
            router,
            kb,
            SessionState(),
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert "media_search_youtube_music" in dry_res.response_text
        assert len(state["keys"]) == keys_snapshot and len(state["opened_urls"]) == urls_snapshot and app_opens == []

        assert router.match("open YouTube").intent == "system_open_app"  # type: ignore[union-attr]
        assert router.match("set a timer for 5 minutes").intent == "productivity_timer"  # type: ignore[union-attr]
        do_match = router.match("Do")
        assert do_match is None or do_match.intent != "system_undo"
        dry_who = router.match("Who do you do if I set open YouTube music, then search for lo-fi")
        assert dry_who is not None and dry_who.intent == "plan_dry_run"
        now_fun = router.match("Now, such fun!")
        assert now_fun is None or now_fun.intent != "system_undo"
        assert router.match("undo that").intent == "system_undo"  # type: ignore[union-attr]

    assert verify_audit_log(audit.path).valid is True


def test_video_resolver_filters_validates_sanitizes_caches_and_handles_timeout(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import time as time_mod

    cfg = MediaAgentConfig(
        allowlist_path=_REPO_ROOT / "config" / "allowlist.yaml",
        resolver_timeout_seconds=0.15,
        resolver_cache_ttl_seconds=1800,
        resolver_max_results=5,
    )
    al = load_media_allowlist(cfg.allowlist_path)

    # 1. Invalid video IDs are rejected cleanly.
    assert is_valid_video_id("dQw4w9WgXcQ") is True
    for bad in ("", "short", "../evil12345", "https://evil.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ!"):
        assert is_valid_video_id(bad) is False
    with pytest.raises(ValueError, match="Rejected invalid YouTube video ID"):
        build_allowlisted_watch_url(
            "youtube", "../badid123", allowed_hosts=al.allowed_url_hosts, allowed_schemes=al.allowed_uri_schemes
        )

    # 2. Provider returning Shorts, live streams, invalid IDs, malicious HTML/ANSI titles, and valid hits.
    raw_entries = [
        {"id": "bad/../id1", "title": "Exploit", "channel": "Evil", "duration": 200, "url": "https://evil.example.com/"},
        {"id": "short123456", "title": "Quick Short", "channel": "Creator", "duration": 25, "url": "https://www.youtube.com/shorts/short123456"},
        {"id": "live1234567", "title": "Live Radio", "channel": "LiveCh", "duration": None, "live_status": "is_live"},
        {
            "id": "valid111111",
            "title": "\x1b[31m<b>Chill</b> Song\x1b[0m",
            "channel": "LoFi <script>alert(1)</script> Girl",
            "duration": 210,
            "live_status": None,
            "url": "https://untrusted.example.com/redirect",
        },
        {
            "id": "valid222222",
            "title": "Unknown Metadata Track",
            "channel": "Indie Artist",
            "duration": None,
            "live_status": None,
            "is_live": None,
        },
    ]

    clock_dt = [datetime.now(timezone.utc)]
    prov = _MockProvider(lambda _q: raw_entries)
    with KnowledgeBase(tmp_path / "cache.db") as kb:
        caplog.set_level(logging.INFO, logger="agents.media_resolver")
        caplog.set_level(logging.INFO, logger="agents.media_agent")
        resolver = VideoResolver(
            cfg,
            allowed_hosts=al.allowed_url_hosts,
            allowed_schemes=al.allowed_uri_schemes,
            watch_templates=al.watch_templates,
            kb=kb,
            provider=prov,
            now_fn=lambda: clock_dt[0],
        )

        # First call resolves live via provider, ignores Shorts/live/bad ID, builds watch URL from template,
        # sanitizes title/channel, caches in web_cache, and never logs raw query at INFO.
        res1 = resolver.resolve("youtube_music", "secret lo-fi query")
        assert res1 is not None
        assert res1.watch_url == "https://music.youtube.com/watch?v=valid111111"
        assert [c.video_id for c in res1.candidates] == ["valid111111", "valid222222"]
        assert res1.candidates[0].title == "Chill Song"
        assert "<script>" not in res1.candidates[0].channel
        assert res1.candidates[0].short_status == "not_short"
        assert res1.candidates[0].live_status == "not_live"
        assert res1.candidates[1].short_status == "unknown"
        assert res1.candidates[1].live_status == "unknown"
        assert res1.candidates[1].metadata_unknown is True
        assert res1.rejected_count == 1
        assert "secret lo-fi query" not in caplog.text
        assert "Exploit" not in caplog.text

        # Missing duration/live metadata candidate explicitly reports unknown Shorts/live status when picked.
        res_unknown = VideoResolver(
            cfg,
            allowed_hosts=al.allowed_url_hosts,
            allowed_schemes=al.allowed_uri_schemes,
            watch_templates=al.watch_templates,
            provider=_MockProvider(
                lambda _q: [
                    {"id": "unkn1111111", "title": "Mystery Audio", "channel": "MysteryCh"}
                ]
            ),
        ).resolve("youtube", "mystery audio")
        assert res_unknown is not None
        assert res_unknown.selected.short_status == "unknown"
        assert res_unknown.selected.live_status == "unknown"
        assert res_unknown.selected.metadata_unknown is True

        # Live queries allow live streams!
        res_live = resolver.resolve("youtube", "lofi radio live")
        assert res_live is not None and res_live.candidates[0].video_id == "live1234567"

        # Within 30 minutes: fresh cache hit makes zero extra provider calls.
        calls_before = len(prov.calls)
        clock_dt[0] = clock_dt[0] + timedelta(minutes=10)
        res_cached = resolver.resolve("youtube", "secret lo-fi query")
        assert res_cached is not None and res_cached.cached is True and res_cached.stale is False
        assert len(prov.calls) == calls_before

        # Beyond 30 minutes & offline (provider error): stale cached IDs are reused cleanly.
        clock_dt[0] = clock_dt[0] + timedelta(minutes=35)
        prov._entries_fn = lambda _q: (_ for _ in ()).throw(ConnectionError("offline"))
        res_offline = resolver.resolve("youtube_music", "secret lo-fi query")
        assert res_offline is not None and res_offline.cached is True and res_offline.stale is True
        assert res_offline.watch_url == "https://music.youtube.com/watch?v=valid111111"

    # Hard timeout test: a stalled worker thread returns immediately at timeout without waiting!
    class _StalledProvider:
        name = "stalled"

        def search_raw(self, _q: str, *, max_results: int = 5, timeout_s: float = 10.0):
            _ = max_results, timeout_s
            time_mod.sleep(1.5)
            return [{"id": "late1111111", "title": "Too Late", "channel": "Slow", "duration": 60}]

    stalled_resolver = VideoResolver(
        cfg,
        allowed_hosts=al.allowed_url_hosts,
        allowed_schemes=al.allowed_uri_schemes,
        watch_templates=al.watch_templates,
        provider=_StalledProvider(),
    )
    t0 = time_mod.perf_counter()
    timed_out_res = stalled_resolver.resolve("youtube", "anything")
    elapsed = time_mod.perf_counter() - t0
    assert timed_out_res is None
    assert elapsed < 0.6


def test_ytdlp_options_and_youtube_api_stub_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    captured_opts: dict[str, Any] = {}

    class _FakeYdl:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *_a) -> None:
            return None

        def extract_info(self, expr: str, download: bool = True) -> dict[str, Any]:
            assert expr == "ytsearch5:test track"
            assert download is False
            return {"entries": [{"id": "abcd1234567", "title": "Track", "channel": "Artist", "duration": 180}]}

    fake_mod = ModuleType("yt_dlp")
    fake_mod.YoutubeDL = _FakeYdl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_mod)

    out = YtDlpProvider().search_raw("test track", max_results=5, timeout_s=10.0)
    assert len(out) == 1
    assert captured_opts["skip_download"] is True
    assert captured_opts["extract_flat"] is True
    assert captured_opts["noplaylist"] is True
    assert captured_opts["quiet"] is True
    assert captured_opts["no_warnings"] is True
    assert captured_opts["ignoreconfig"] is True
    assert captured_opts["cookiefile"] is None
    assert captured_opts["cookiesfrombrowser"] is None
    assert captured_opts["plugin_dirs"] == []

    # Disabled-by-default YouTube Data API v3 stub refuses cleanly unless opted in.
    stub = YouTubeDataApiV3Provider(MediaAgentConfig(youtube_api_enabled=False))
    with pytest.raises(Exception, match="disabled"):
        stub.search_raw("test")


def test_media_end_to_end_playback_followups_expiry_spotify_one_tab_and_no_undo(
    tmp_path: Path,
) -> None:
    now_mono = [100.0]
    ctx_mem = ContextMemory(max_turns=10, media_session_ttl_s=600.0, clock_fn=lambda: now_mono[0])

    sample_entries = [
        {"id": "vid11111111", "title": "First Calm Song", "channel": "Channel One", "duration": 200},
        {"id": "vid22222222", "title": "Second Calm Song", "channel": "Channel Two", "duration": 220},
        {"id": "vid33333333", "title": "Third Calm Song", "channel": "Channel Three", "duration": 240},
        {"id": "vid44444444", "title": "Unknown Status Song", "channel": "Channel Four"},
        {"id": "vid55555555", "title": "Fifth Calm Song", "channel": "Channel Five", "duration": 190},
    ]
    agent, state, printed = _make_media_harness(
        tmp_path,
        entries_fn=lambda q: [] if "empty" in q.lower() else sample_entries,
        context_memory=ctx_mem,
        clock_fn=lambda: now_mono[0],
    )
    sys_opens: list[str] = []
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={
                "youtube": AllowlistedApp(
                    key="youtube", aliases=("youtube",), uri="https://www.youtube.com", source="desktop"
                ),
                "youtube music": AllowlistedApp(
                    key="youtube music", aliases=("youtube music",), uri="https://music.youtube.com", source="desktop"
                ),
            },
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(open_app_fn=lambda a: sys_opens.append(a.key) or f"Opened {a.key}."),
    )
    audit = AuditLogger(tmp_path / "audit.jsonl")
    undo_stack = UndoStack(max_entries=10)
    orch = Orchestrator(
        [sys_agent, agent],
        gate=PermissionGate(audit_logger=audit),
        audit_logger=audit,
        undo_stack=undo_stack,
        allow_retry=True,
    )
    router = _router()
    corrector = _corrector(tmp_path)
    planner = Planner(router=router, registry=orch.registry)
    session = SessionState(context_memory=ctx_mem, undo_stack=undo_stack)

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        # 1. One-tab guarantee: "open YouTube and play ..." triggers ONE watch URL call, NO open app, NO undo.
        r1 = _handle_nlu(
            "open YouTube and play lo-fi study",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert sys_opens == []
        assert state["opened_urls"] == ["https://www.youtube.com/watch?v=vid11111111"]
        assert r1.response_text == "Playing First Calm Song by Channel One."
        assert len(undo_stack.entries) == 0

        # Bare pause still works via VK_MEDIA_PLAY_PAUSE even with no playback undo.
        r_pause = _handle_nlu("pause", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert r_pause.handled and state["keys"][-1] == VK_MEDIA_PLAY_PAUSE

        # 2. Active session follow-ups within 10 minutes: "play another one", "next result", "play the second one".
        r_another = _handle_nlu("play another one", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["opened_urls"][-1] == "https://www.youtube.com/watch?v=vid22222222"
        assert "Second Calm Song" in r_another.response_text

        r_next_res = _handle_nlu("next result", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["opened_urls"][-1] == "https://www.youtube.com/watch?v=vid33333333"
        assert "Third Calm Song" in r_next_res.response_text

        r_fourth = _handle_nlu("play the fourth one", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["opened_urls"][-1] == "https://www.youtube.com/watch?v=vid44444444"
        assert "Unknown Status Song" in r_fourth.response_text
        assert "unknown" in r_fourth.response_text.lower()

        r_second = _handle_nlu("play the second one", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert state["opened_urls"][-1] == "https://www.youtube.com/watch?v=vid22222222"

        # 3. Expire the 10-minute media session -> expired session never intercepts normal commands!
        now_mono[0] = 800.0  # > 100.0 + 600.0
        assert ctx_mem.get_active_media_session() is None
        assert ctx_mem.resolve_followup("next") == "next"
        assert ctx_mem.resolve_followup("louder") == "volume up"
        assert ctx_mem.resolve_followup("search for Python") == "search for Python"
        r_expired_pick = _handle_nlu("play another one", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert "no active media results" in r_expired_pick.response_text.lower()

        # 4. Dry-run makes zero resolver or open_target calls.
        urls_before = len(state["opened_urls"])
        dry = _handle_nlu(
            "what would you do if I said play jazz classics on YouTube Music",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert "media_play_youtube_music" in dry.response_text
        assert len(state["opened_urls"]) == urls_before

        # 5. Spotify search-only honest response (never claims playback).
        r_sp = _handle_nlu(
            "play Midnight City on Spotify",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert state["opened_urls"][-1] == "https://open.spotify.com/search/Midnight+City"
        assert r_sp.response_text == "I opened Spotify search for Midnight City. I can't start a specific song."

        # 6. No results -> fallback to search URL cleanly.
        r_empty = _handle_nlu(
            "play empty query track on YouTube",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            verification=_HIGH_VER,
            audit_logger=audit,
        )
        assert state["opened_urls"][-1] == "https://www.youtube.com/results?search_query=empty+query+track"
        assert r_empty.response_text == "I couldn't pick a video, so I opened the search results."

    assert printed  # sanitized terminal details printed
    assert verify_audit_log(audit.path).valid is True


def test_resolve_chrome_proxy_exe_requires_real_program_files_chrome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pf = tmp_path / "Program Files"
    chrome_dir = pf / "Google" / "Chrome" / "Application"
    chrome_dir.mkdir(parents=True)
    proxy_exe = chrome_dir / "chrome_proxy.exe"
    real_chrome = chrome_dir / "chrome.exe"
    proxy_exe.write_text("", encoding="utf-8")
    real_chrome.write_text("", encoding="utf-8")

    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Program Files (x86)"))
    monkeypatch.setenv("PROGRAMW6432", "")

    assert _resolve_chrome_proxy_exe(proxy_exe) == real_chrome.resolve()

    # Reject chrome.exe located outside Program Files (e.g., Downloads or Temp).
    evil_dir = tmp_path / "Downloads" / "FakeChrome"
    evil_dir.mkdir(parents=True)
    evil_proxy = evil_dir / "chrome_proxy.exe"
    evil_chrome = evil_dir / "chrome.exe"
    evil_proxy.write_text("", encoding="utf-8")
    evil_chrome.write_text("", encoding="utf-8")
    assert _resolve_chrome_proxy_exe(evil_proxy) is None


def test_popen_launch_shell_false_shortcut_discovery_replace_window_and_missing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import sys
    from types import ModuleType
    from agents import media_agent as ma_mod

    # 1. Verify COM shortcut resolution + real subprocess.Popen(..., shell=False) + DEBUG logging only.
    pf = tmp_path / "Program Files"
    app_dir = pf / "Google" / "Chrome" / "Application"
    app_dir.mkdir(parents=True)
    (app_dir / "chrome_proxy.exe").write_text("", encoding="utf-8")
    real_chrome = app_dir / "chrome.exe"
    real_chrome.write_text("", encoding="utf-8")
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.setenv("ProgramFiles(x86)", "")
    monkeypatch.setenv("PROGRAMW6432", "")

    desktop = tmp_path / "home" / "Desktop"
    desktop.mkdir(parents=True)
    lnk = desktop / "YouTube Music.lnk"
    lnk.write_text("", encoding="utf-8")
    monkeypatch.setattr(ma_mod.Path, "home", classmethod(lambda _cls: tmp_path / "home"))
    monkeypatch.setenv("PUBLIC", "")
    monkeypatch.setenv("APPDATA", "")
    monkeypatch.setenv("ProgramData", "")

    class _FakeShortcutObj:
        Targetpath = str(app_dir / "chrome_proxy.exe")
        Arguments = "--profile-directory=Default --app-id=cinhimbnkkaeohfgghhklpknlkffjgod"

    fake_win32com = ModuleType("win32com")
    fake_client = ModuleType("win32com.client")
    fake_client.Dispatch = lambda _name: type(  # type: ignore[attr-defined]
        "_S", (), {"CreateShortcut": lambda _s, _p: _FakeShortcutObj()}
    )()
    fake_win32com.client = fake_client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "win32com", fake_win32com)
    monkeypatch.setitem(sys.modules, "win32com.client", fake_client)

    popen_calls: list[tuple[list[str], bool]] = []

    class _MockPopenProc:
        pid = 4321

    def _mock_subprocess_popen(argv: list[str], *, shell: bool = True, **_kw: Any):
        popen_calls.append((list(argv), shell))
        return _MockPopenProc()

    monkeypatch.setattr(ma_mod.subprocess, "Popen", _mock_subprocess_popen)
    monkeypatch.setattr(ma_mod, "_default_snapshot_hwnds", lambda: set())
    monkeypatch.setattr(
        ma_mod,
        "_default_find_untracked_windows",
        lambda _svc, _target=None, exclude_hwnds=None: [],
    )
    monkeypatch.setattr(
        ma_mod,
        "_default_track_new_windows",
        lambda proc, svc, target, _b, timeout_s=5.0: [
            TrackedMediaWindow(svc, hwnd=9001, pid=proc.pid, exe_name=target.exe_path.name, app_id=target.app_id)
        ],
    )
    closed_hwnds: list[int] = []

    def _mock_close_and_wait(wins: list[TrackedMediaWindow], wait_s: float = 2.0):
        _ = wait_s
        for w in wins:
            closed_hwnds.append(w.hwnd)
        return wins, []

    monkeypatch.setattr(ma_mod, "_default_close_hwnds_and_wait", _mock_close_and_wait)

    cfg = MediaAgentConfig(allowlist_path=_REPO_ROOT / "config" / "allowlist.yaml", replace_previous_window=True)
    al = load_media_allowlist(cfg.allowlist_path)
    resolver = VideoResolver(
        cfg,
        allowed_hosts=al.allowed_url_hosts,
        allowed_schemes=al.allowed_uri_schemes,
        watch_templates=al.watch_templates,
        provider=_MockProvider(
            lambda _q: [
                {"id": "song1111111", "title": "Quiet Nights", "channel": "Jazz Trio", "duration": 200},
                {"id": "song2222222", "title": "Rainy Cafe", "channel": "LoFi Beats", "duration": 210},
            ]
        ),
    )

    caplog.set_level(logging.DEBUG, logger="agents.media_agent")
    agent = MediaAgent(cfg, allowlist=al, resolver=resolver)
    r1 = agent.run({"query": "quiet nights"}, _ctx("media_play_youtube_music", "play quiet nights on youtube music"))
    assert r1.success is True
    assert agent.wait_for_tracking(timeout=1.0) is True
    assert popen_calls == [
        (
            [
                str(real_chrome.resolve()),
                "--profile-directory=Default",
                "--app=https://music.youtube.com/watch?v=song1111111",
            ],
            False,
        )
    ]

    # Condition 4 + Task 6: exe/args DEBUG only; INFO has tracked=, windows_closed=, launch_ms= (no titles/queries).
    info_msgs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    debug_msgs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.DEBUG]
    assert any("chrome.exe" in m and "--profile-directory=Default" in m for m in debug_msgs)
    assert any("windows_closed=0" in m and "launch_ms=" in m for m in info_msgs)
    assert any("tracked=True" in m for m in info_msgs)
    assert all("chrome.exe" not in m and "Quiet Nights" not in m and "quiet nights" not in m for m in info_msgs)

    # Playing a second track replaces (WM_CLOSE) Swiby's tracked window 9001 BEFORE launching next Popen.
    agent.run({}, _ctx("media_play_result_choice", "play another one"))
    agent.wait_for_tracking(timeout=1.0)
    assert closed_hwnds == [9001]
    assert len(popen_calls) == 2

    # 2. Missing shortcut fallback opens via os.startfile and warns default browser may not close cleanly.
    startfile_urls: list[str] = []
    agent_fallback = MediaAgent(
        cfg,
        allowlist=al,
        actions=MediaActions(
            find_shortcut_fn=lambda _svc: None,
            open_target_fn=lambda url: startfile_urls.append(url),
        ),
        resolver=resolver,
    )
    r_fb = agent_fallback.run({"query": "quiet nights"}, _ctx("media_play_youtube", "play quiet nights on youtube"))
    assert r_fb.success is True
    assert startfile_urls == ["https://www.youtube.com/watch?v=song1111111"]
    assert "I opened it in your default browser, so I may not be able to close it." in r_fb.message


def test_window_diff_tracking_close_then_launch_single_playback_and_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import sys
    from types import ModuleType
    from agents import media_agent as ma_mod

    target = MediaAppTarget(
        service="youtube",
        exe_path=Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        fixed_args=("--profile-directory=Default",),
        app_id="agimnkijcaahngcdmfeangaknmldooml",
    )

    class _P:
        pid = 500  # Exits after handoff to existing Chrome PID 9999

    # 1. Diff-based tracking finds new Chrome_WidgetWin_1 window after delay even when PID != proc.pid;
    # ignores normal Chrome/Edge/Brave tabs, IDEs, Notepad, and wrong service.
    polls = [
        {
            10: ("Existing - YouTube", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
            11: ("Cool Song - YouTube - Google Chrome", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
            12: ("Cool Song - YouTube - Microsoft Edge", "Chrome_WidgetWin_1", 888, "msedge.exe"),
            13: ("Cool Song - YouTube - Brave", "Chrome_WidgetWin_1", 777, "brave.exe"),
            14: ("Untitled - Notepad", "Notepad", 666, "notepad.exe"),
            15: ("Swiby - YouTube", "Chrome_WidgetWin_1", 555, "code.exe"),
        },
        {
            10: ("Existing - YouTube", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
            11: ("Cool Song - YouTube - Google Chrome", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
            30: ("New Relaxing Song - YouTube", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
        },
    ]
    poll_idx = [0]

    def _poll_windows():
        idx = min(poll_idx[0], len(polls) - 1)
        poll_idx[0] += 1
        return polls[idx]

    monkeypatch.setattr(ma_mod, "_list_visible_windows", _poll_windows)
    found_delayed = ma_mod._default_track_new_windows(
        _P(), "youtube", target, before_hwnds={10, 11, 12, 13, 14, 15}, timeout_s=0.3, poll_interval_s=0.01
    )
    assert len(found_delayed) == 1
    assert found_delayed[0].hwnd == 30 and found_delayed[0].pid == 9999

    # Multiple new matching windows -> track ALL of them.
    monkeypatch.setattr(
        ma_mod,
        "_list_visible_windows",
        lambda: {
            10: ("Existing - YouTube", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
            41: ("Track One - YouTube", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
            42: ("Track Two - YouTube", "Chrome_WidgetWin_1", 9999, "chrome.exe"),
        },
    )
    found_multi = ma_mod._default_track_new_windows(
        _P(), "youtube", target, before_hwnds={10}, timeout_s=0.05, poll_interval_s=0.01
    )
    assert [w.hwnd for w in found_multi] == [41, 42]

    # Zero matching windows -> returns [] cleanly; background thread logs tracked=False.
    monkeypatch.setattr(
        ma_mod,
        "_list_visible_windows",
        lambda: {10: ("Cool Song - YouTube - Google Chrome", "Chrome_WidgetWin_1", 9999, "chrome.exe")},
    )
    assert ma_mod._default_track_new_windows(_P(), "youtube", target, before_hwnds={10}, timeout_s=0.03, poll_interval_s=0.01) == []

    # 2. _default_find_untracked_windows NEVER matches Chrome/Edge/Brave browser tabs!
    monkeypatch.setattr(
        ma_mod,
        "_list_visible_windows",
        lambda: {
            7001: ("Lo-Fi Hip Hop - YouTube", "Chrome_WidgetWin_1", 201, "chrome.exe"),
            7002: ("Cool Video - YouTube - Google Chrome", "Chrome_WidgetWin_1", 201, "chrome.exe"),
            7003: ("Cool Video - YouTube - Microsoft Edge", "Chrome_WidgetWin_1", 202, "chrome.exe"),
            7004: ("Cool Video - YouTube - Brave", "Chrome_WidgetWin_1", 203, "chrome.exe"),
            7005: ("Rain Mix - YouTube Music", "Chrome_WidgetWin_1", 201, "chrome.exe"),
        },
    )
    monkeypatch.setattr(ma_mod, "_cmdline_has_appid", lambda _pid, _aid: False)
    untracked_yt = ma_mod._default_find_untracked_windows("youtube", target)
    assert [w.hwnd for w in untracked_yt] == [7001]

    # _default_close_hwnds_and_wait sends WM_CLOSE to exact HWND and waits for IsWindow == False.
    wm_closed: list[tuple[int, int]] = []
    open_set = {7001}
    fake_win32con = ModuleType("win32con")
    fake_win32con.WM_CLOSE = 0x0010  # type: ignore[attr-defined]
    fake_win32gui = ModuleType("win32gui")
    fake_win32gui.IsWindow = lambda hwnd: hwnd in open_set  # type: ignore[attr-defined]
    fake_win32gui.GetWindowText = lambda hwnd: "Lo-Fi Hip Hop - YouTube" if hwnd == 7001 else ""  # type: ignore[attr-defined]

    def _post_msg(hwnd, msg, _w, _l):
        wm_closed.append((hwnd, msg))
        open_set.discard(hwnd)

    fake_win32gui.PostMessage = _post_msg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "win32con", fake_win32con)
    monkeypatch.setitem(sys.modules, "win32gui", fake_win32gui)
    closed_res, still_res = ma_mod._default_close_hwnds_and_wait(untracked_yt, wait_s=0.3, poll_interval_s=0.01)
    assert [w.hwnd for w in closed_res] == [7001] and still_res == []
    assert wm_closed == [(7001, 0x0010)]

    # 3. End-to-end close-then-launch order, close_untracked_matches message, close-timeout message,
    # single_playback (YouTube closes YouTube Music and vice versa), follow-ups, "close it" vs "stop it", and "Cross YouTube".
    monkeypatch.undo()
    caplog.set_level(logging.INFO, logger="agents.media_agent")
    ctx_mem = ContextMemory(max_turns=10, media_session_ttl_s=600.0)
    entries = [
        {"id": "trk11111111", "title": "Focus Beats", "channel": "Studio", "duration": 180},
        {"id": "trk22222222", "title": "Second Beats", "channel": "Studio B", "duration": 190},
        {"id": "trk33333333", "title": "Third Beats", "channel": "Studio C", "duration": 210},
    ]
    agent, state, _ = _make_media_harness(
        tmp_path,
        entries_fn=lambda _q: entries,
        context_memory=ctx_mem,
        single_playback=True,
        close_untracked_matches=True,
    )
    # Seed an untracked pre-existing YouTube window (Condition 2).
    state["untracked_windows"].append(
        TrackedMediaWindow("youtube", hwnd=8801, pid=999, exe_name="chrome.exe")
    )

    intents_path = _REPO_ROOT / "config" / "intents.yaml"
    router = IntentRouter(intents_path=intents_path, enable_semantic=False)
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(apps={}, file_search=FileSearchConfig((), 5, 3), screenshots_dir=tmp_path),
    )
    audit = AuditLogger(tmp_path / "media_window.jsonl")
    orch = Orchestrator([sys_agent, agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
    session = SessionState(context_memory=ctx_mem)
    corrector = _corrector(tmp_path)

    with KnowledgeBase(tmp_path / "mw.db") as kb:
        # Step A: Playing closes untracked 8801 FIRST ("Closed the previous YouTube window.") before Popen!
        res_yt = _handle_nlu("play focus beats on YouTube", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        agent.wait_for_tracking(timeout=1.0)
        assert "Closed the previous YouTube window." in res_yt.response_text
        assert "Playing Focus Beats by Studio." in res_yt.response_text
        assert state["events"][:2] == [
            "wm_close:8801",
            "popen:https://www.youtube.com/watch?v=trk11111111",
        ]
        tracked_1 = agent.tracked_windows[0].hwnd  # 5101

        # Step B: Single playback across services: playing YouTube Music closes YouTube window 5101 first!
        state["events"].clear()
        res_ytm = _handle_nlu("play focus beats on YouTube Music", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        agent.wait_for_tracking(timeout=1.0)
        assert res_ytm.handled
        assert state["events"] == [
            f"wm_close:{tracked_1}",
            "popen:https://music.youtube.com/watch?v=trk11111111",
        ]
        tracked_2 = agent.tracked_windows[0].hwnd  # 5102

        # Step C: Follow-up "play another one" uses the SAME close-then-launch path.
        state["events"].clear()
        _handle_nlu("play another one", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        agent.wait_for_tracking(timeout=1.0)
        assert state["events"] == [
            f"wm_close:{tracked_2}",
            "popen:https://music.youtube.com/watch?v=trk22222222",
        ]
        tracked_3 = agent.tracked_windows[0].hwnd  # 5103

        # Step D: If previous window refuses to close (remains IsWindow), warn and STILL launch!
        state["still_open_hwnds"].add(tracked_3)
        res_stuck = _handle_nlu("play the third one", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        agent.wait_for_tracking(timeout=1.0)
        assert "The previous window is still open." in res_stuck.response_text
        assert state["opened_urls"][-1] == "https://music.youtube.com/watch?v=trk33333333"
        state["still_open_hwnds"].clear()

        # Step E: "close it" closes tracked media window; "stop it" dispatches VK_MEDIA_STOP.
        res_close = _handle_nlu("close it", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert res_close.intent == "media_close"
        assert "Closed" in res_close.response_text
        assert state["keys"] == []

        # Step F: Condition 5 regression: "Cross YouTube" still closes the YouTube window.
        _handle_nlu("play focus beats on YouTube", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        agent.wait_for_tracking(timeout=1.0)
        closed_before = len(state["closed_hwnds"])
        res_cross = _handle_nlu("Cross YouTube", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert res_cross.intent == "media_close"
        assert "Closed YouTube." in res_cross.response_text
        assert len(state["closed_hwnds"]) == closed_before + 1

    assert verify_audit_log(audit.path).valid is True


def test_vague_queries_ask_clarification_hold_30s_and_bypass_recognized_commands(
    tmp_path: Path,
) -> None:
    now_mono = [100.0]
    prov = _MockProvider(
        lambda _q: [{"id": "song9999999", "title": "Bohemian Rhapsody", "channel": "Queen", "duration": 355}]
    )
    cfg = MediaAgentConfig(allowlist_path=_REPO_ROOT / "config" / "allowlist.yaml", clarification_ttl_seconds=30.0)
    al = load_media_allowlist(cfg.allowlist_path)
    ctx_mem = ContextMemory(max_turns=10, media_session_ttl_s=600.0, clock_fn=lambda: now_mono[0])
    agent, state, _ = _make_media_harness(
        tmp_path,
        resolver=VideoResolver(
            cfg,
            allowed_hosts=al.allowed_url_hosts,
            allowed_schemes=al.allowed_uri_schemes,
            watch_templates=al.watch_templates,
            provider=prov,
        ),
        context_memory=ctx_mem,
        clock_fn=lambda: now_mono[0],
    )
    sys_agent = SystemAgent(
        SystemAgentConfig(_REPO_ROOT / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={"notepad": AllowlistedApp(key="notepad", aliases=("notepad",), command=("notepad.exe",))},
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(open_app_fn=lambda a: f"Opened {a.key}.", is_app_running_fn=lambda _a: True),
    )
    intents_path = _REPO_ROOT / "config" / "intents.yaml"
    router = IntentRouter(intents_path=intents_path, enable_semantic=False)
    corrector = _corrector(tmp_path)
    audit = AuditLogger(tmp_path / "vague.jsonl")

    with KnowledgeBase(tmp_path / "vague.db") as kb:
        prod_agent = ProductivityAgent(kb, ProductivityConfig())
        orch = Orchestrator([sys_agent, agent, prod_agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
        session = SessionState(context_memory=ctx_mem)

        # 1. All vague phrases ask "Which song or artist?" without searching or pressing play key.
        for vague in (
            "play the song",
            "play a song",
            "play the first song",
            "play something",
            "play music",
            "play the song on YouTube",
            "play something on YouTube Music",
        ):
            r = _handle_nlu(vague, corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
            assert r.response_text == "Which song or artist?"
            assert prov.calls == []
            assert state["keys"] == []
            assert state["opened_urls"] == []

        # 2. Condition 4: while slot is open, recognised commands go cleanly to normal routing.
        for cmd, expected_intent in (
            ("what time is it", "system_time"),
            ("pause", "media_pause"),
            ("stop", "media_pause"),
            ("open notepad", "system_open_app"),
            ("close YouTube", "media_close"),
            ("set a timer for 5 minutes", "productivity_timer"),
            ("take a note: call Alice", "productivity_note"),
        ):
            _handle_nlu("play the song on YouTube", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
            assert agent.has_pending_query_clarification() is True
            out = _handle_nlu(cmd, corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
            assert out.intent == expected_intent
            assert agent.has_pending_query_clarification() is False

        # 3. Unrecognised reply fills the slot within 30s and plays on saved service.
        _handle_nlu("play the song on YouTube", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert agent.has_pending_query_clarification() is True
        res_filled = _handle_nlu("Bohemian Rhapsody", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        agent.wait_for_tracking(timeout=1.0)
        assert res_filled.intent == "media_play_youtube"
        assert "Bohemian Rhapsody" in res_filled.response_text
        assert state["opened_urls"][-1] == "https://www.youtube.com/watch?v=song9999999"

        # 4. After 30s expiration, the slot expires cleanly.
        _handle_nlu("play something on YouTube Music", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert agent.has_pending_query_clarification() is True
        now_mono[0] = 131.0  # +31s > 30s TTL
        assert agent.has_pending_query_clarification() is False
        res_after_exp = _handle_nlu("Bohemian Rhapsody", corrector, router, kb, session, orchestrator=orch, verification=_HIGH_VER, audit_logger=audit)
        assert res_after_exp.intent == "unmatched"

    assert verify_audit_log(audit.path).valid is True
