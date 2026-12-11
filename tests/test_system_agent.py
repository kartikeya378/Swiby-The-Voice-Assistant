"""Tests for SystemAgent actions, allowlist enforcement, and safe file search."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from agents.system_agent import (
    AllowlistedApp,
    AppDiscoveryConfig,
    FileSearchConfig,
    SystemActions,
    SystemAgent,
    SystemAllowlist,
    _window_matches_app,
    discover_windows_apps,
    load_allowlist,
)
from core.config import SystemAgentConfig
from orchestrator.base import AgentContext, RiskLevel
from orchestrator.gate import Orchestrator, PermissionGate
from security.speaker_id import VerificationResult


def _ctx(intent: str, transcript: str = "") -> AgentContext:
    return AgentContext(
        speaker_score=0.6,
        high_confidence=True,
        raw_transcript=transcript,
        normalized_transcript=transcript,
        intent=intent,
    )


def _make_agent(
    tmp_path: Path,
    search_dirs: tuple[Path, ...] = (),
    risk_level: RiskLevel = "low",
) -> tuple[SystemAgent, dict[str, Any]]:
    state: dict[str, Any] = {
        "volume": 40,
        "muted": False,
        "brightness": 60,
        "locked": False,
        "opened": [],
        "closed": [],
        "screenshots": [],
    }

    def open_app(app: AllowlistedApp) -> str:
        state["opened"].append((app.key, app.command, app.uri))
        return f"Opened {app.key}."

    def close_app(app: AllowlistedApp) -> int:
        state["closed"].append(app.key)
        return 1 if app.key == "notepad" else 0

    def get_vol() -> int:
        return int(state["volume"])

    def set_vol(level: int) -> int:
        clamped = max(0, min(100, level))
        state["volume"] = clamped
        return clamped

    def set_mute(muted: bool) -> bool:
        state["muted"] = muted
        return muted

    def get_bri() -> int:
        return int(state["brightness"])

    def set_bri(level: int) -> int:
        clamped = max(0, min(100, level))
        state["brightness"] = clamped
        return clamped

    def lock() -> bool:
        state["locked"] = True
        return True

    def shot(target_dir: Path) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / "screenshot_test.png"
        out.write_bytes(b"PNG")
        state["screenshots"].append(out)
        return out

    def status() -> dict[str, Any]:
        return {
            "cpu_percent": 18.4,
            "memory_percent": 52.0,
            "battery_percent": 85,
            "power_plugged": True,
        }

    allowlist = SystemAllowlist(
        apps={
            "notepad": AllowlistedApp(
                key="notepad",
                aliases=("notepad", "text editor"),
                command=("notepad.exe",),
                process_name="notepad.exe",
            ),
            "chrome": AllowlistedApp(
                key="chrome",
                aliases=("chrome", "the browser"),
                command=("C:/Chrome/chrome.exe",),
                process_name="chrome.exe",
            ),
            "youtube_music": AllowlistedApp(
                key="youtube_music",
                aliases=("youtube music",),
                uri="https://music.youtube.com",
            ),
        },
        file_search=FileSearchConfig(directories=search_dirs, max_results=5, max_depth=3),
        screenshots_dir=tmp_path / "screenshots",
    )

    cfg = SystemAgentConfig(
        allowlist_path=tmp_path / "allowlist.yaml",
        default_volume_step=10,
        default_brightness_step=15,
    )
    actions = SystemActions(
        open_app_fn=open_app,
        close_app_fn=close_app,
        get_volume_fn=get_vol,
        set_volume_fn=set_vol,
        set_mute_fn=set_mute,
        get_brightness_fn=get_bri,
        set_brightness_fn=set_bri,
        lock_screen_fn=lock,
        screenshot_fn=shot,
        status_fn=status,
        now_fn=lambda: datetime(2026, 12, 9, 14, 5, 0),
    )
    return SystemAgent(cfg, allowlist=allowlist, actions=actions, risk_level=risk_level), state


def test_load_default_allowlist_yaml() -> None:
    path = Path(__file__).resolve().parent.parent / "config" / "allowlist.yaml"
    allowlist = load_allowlist(path, run_discovery=False)
    assert "notepad" in allowlist.apps
    assert "chrome" in allowlist.apps
    assert "edge" not in allowlist.apps
    assert allowlist.discovery.enabled is True
    assert "telegram" in allowlist.discovery.blocked_keywords
    assert allowlist.file_search.max_results == 10

    ag = SystemAgent(SystemAgentConfig(path), allowlist=allowlist)
    for variant in ("notepad", "note pad", "windows notepad", "microsoft notepad", "text editor"):
        hit = ag._resolve_app(variant)
        assert hit is not None and hit.key == "notepad"


def test_app_resolution_desktop_youtube_purple_diary_and_blocklist(tmp_path: Path) -> None:
    yt_lnk = tmp_path / "YouTube.lnk"
    yt_lnk.write_text("", encoding="utf-8")
    ytm_lnk = tmp_path / "YouTube Music.lnk"
    ytm_lnk.write_text("", encoding="utf-8")

    disc = AppDiscoveryConfig(
        enabled=True,
        blocked_names=("settings", "word"),
        blocked_keywords=("telegram", "microsoft", "uninstall"),
        blocked_appid_prefixes=("TelegramMessengerLLP.", "Microsoft.Office."),
    )
    allowlist = SystemAllowlist(
        apps={
            "youtube": AllowlistedApp(
                key="youtube",
                aliases=("youtube",),
                shortcut_path=yt_lnk,
                source="desktop",
            ),
            "youtube music": AllowlistedApp(
                key="youtube music",
                aliases=("youtube music",),
                shortcut_path=ytm_lnk,
                source="desktop",
            ),
            "purple diary": AllowlistedApp(
                key="purple diary",
                aliases=("purple diary",),
                app_id="ColorHubOnline.PurpleDiary_123!purplediary",
                source="apps_folder",
            ),
        },
        file_search=FileSearchConfig(directories=(), max_results=5, max_depth=3),
        screenshots_dir=tmp_path / "screenshots",
        discovery=disc,
        blocked_labels=frozenset({"telegram desktop", "settings", "microsoft store", "word"}),
    )

    launched: list[AllowlistedApp] = []
    cfg = SystemAgentConfig(allowlist_path=tmp_path / "allowlist.yaml")
    agent = SystemAgent(
        cfg,
        allowlist=allowlist,
        actions=SystemActions(open_app_fn=lambda app: launched.append(app) or f"Opened {app.key}."),
    )

    r_yt = agent.run({"app": "you tube"}, _ctx("system_open_app", "open you tube"))
    assert r_yt.success is True
    assert launched[-1].shortcut_path == yt_lnk

    r_pd = agent.run({"app": "purple dairy"}, _ctx("system_open_app", "open purple dairy"))
    assert r_pd.success is True
    assert launched[-1].key == "purple diary"
    assert launched[-1].app_id == "ColorHubOnline.PurpleDiary_123!purplediary"
    assert r_pd.data.get("_non_retryable") is True

    for blocked_name in ("telegram", "settings", "microsoft store", "word"):
        res = agent.run({"app": blocked_name}, _ctx("system_open_app"))
        assert res.success is False
        assert "blocked" in res.message.lower()

    # Check discovery helper filters out blocked apps cleanly.
    merged, blocked = discover_windows_apps(
        AppDiscoveryConfig(
            enabled=True,
            scan_desktop=False,
            scan_start_menu=False,
            scan_apps_folder=False,
            blocked_names=("settings",),
            blocked_keywords=("telegram", "microsoft"),
        ),
        allowlist.apps,
    )
    assert "youtube" in merged
    assert "settings" in blocked


def test_system_agent_open_close_and_rejects_unlisted_app(tmp_path: Path) -> None:
    agent, state = _make_agent(tmp_path)

    r_open = agent.run({"app": "the browser"}, _ctx("system_open_app", "open the browser"))
    assert r_open.success is True
    assert state["opened"][0][0] == "chrome"
    assert state["opened"][0][1] == ("C:/Chrome/chrome.exe",)

    r_bad = agent.run({"app": "cmd && calc"}, _ctx("system_open_app", "open cmd && calc"))
    assert r_bad.success is False
    assert r_bad.message == "I couldn't find an app called cmd && calc."
    assert "allowlist" not in r_bad.message.lower()
    assert len(state["opened"]) == 1

    r_close = agent.run({"app": "notepad"}, _ctx("system_close_app", "close notepad"))
    assert r_close.success is True
    assert state["closed"] == ["notepad"]


def test_system_agent_volume_brightness_lock_screenshot_time_status(tmp_path: Path) -> None:
    agent, state = _make_agent(tmp_path)

    r_vol_up = agent.run({"direction": "up"}, _ctx("system_volume", "turn volume up"))
    assert r_vol_up.success is True
    assert state["volume"] == 50

    r_vol_set = agent.run({"level": "85"}, _ctx("system_volume", "set volume to 85"))
    assert r_vol_set.success is True
    assert state["volume"] == 85

    r_mute = agent.run({"action": "mute"}, _ctx("system_volume", "mute"))
    assert r_mute.success is True and state["muted"] is True

    r_bri = agent.run({"direction": "down"}, _ctx("system_brightness", "brightness down"))
    assert r_bri.success is True and state["brightness"] == 45

    r_shot = agent.run({}, _ctx("system_screenshot", "take a screenshot"))
    assert r_shot.success is True and len(state["screenshots"]) == 1

    r_lock = agent.run({}, _ctx("security_lock", "lock screen"))
    assert r_lock.success is True and state["locked"] is True

    r_time = agent.run({"kind": "time"}, _ctx("system_time", "what time is it"))
    assert "2:05 PM" in r_time.message

    r_date = agent.run({"kind": "date"}, _ctx("system_time", "what is the date"))
    assert "December 09, 2026" in r_date.message

    r_status = agent.run({"metric": "battery"}, _ctx("system_status", "battery status"))
    assert "85 percent" in r_status.message


def test_system_agent_file_search_respects_allowlisted_directories(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    nested = docs / "sub"
    secret = tmp_path / "secret"
    nested.mkdir(parents=True)
    secret.mkdir(parents=True)
    (nested / "quarterly_budget_2026.csv").write_text("1,2", encoding="utf-8")
    (secret / "quarterly_budget_secret.csv").write_text("9,9", encoding="utf-8")

    agent, _ = _make_agent(tmp_path, search_dirs=(docs,))
    res = agent.run({"query": "budget"}, _ctx("system_file_search", "find file budget"))

    assert res.success is True
    found = res.data["matches"]
    assert len(found) == 1
    assert "quarterly_budget_2026.csv" in found[0]
    assert "secret" not in found[0]


def test_system_agent_dispatches_via_orchestrator_gate(tmp_path: Path) -> None:
    agent, _ = _make_agent(tmp_path, risk_level="medium")
    orch = Orchestrator([agent], gate=PermissionGate())

    low_verify = VerificationResult(verified=True, score=0.25, threshold=0.22, high_confidence=False)
    high_verify = VerificationResult(verified=True, score=0.55, threshold=0.22, high_confidence=True)

    denied = orch.dispatch("system_time", {}, _ctx("system_time"), low_verify)
    assert denied is not None and denied.success is False

    allowed = orch.dispatch("system_time", {}, _ctx("system_time"), high_verify)
    assert allowed is not None and allowed.success is True


def test_window_matches_app_handles_uwp_pwa_explorer_and_ide_guard() -> None:
    youtube = AllowlistedApp(key="youtube", aliases=("youtube",), source="desktop")
    purple = AllowlistedApp(key="purple diary", aliases=("purple diary",), source="apps_folder")
    explorer = AllowlistedApp(key="explorer", aliases=("explorer",), source="config")
    vscode = AllowlistedApp(key="visual studio code", aliases=("visual studio code",), source="apps_folder")

    assert _window_matches_app("Lo-fi Beats - YouTube", "Chrome_WidgetWin_1", "chrome_proxy.exe", youtube, None) is True
    assert _window_matches_app("YouTube Music", "Chrome_WidgetWin_1", "chrome_proxy.exe", youtube, None) is False
    assert _window_matches_app("Purple Diary", "ApplicationFrameWindow", "ApplicationFrameHost.exe", purple, None) is True
    assert _window_matches_app("Swiby - youtube.py - Visual Studio Code", "Chrome_WidgetWin_1", "code.exe", youtube, None) is False
    assert _window_matches_app("Swiby - Visual Studio Code", "Chrome_WidgetWin_1", "code.exe", vscode, None) is True
    assert _window_matches_app("Documents", "CabinetWClass", "explorer.exe", explorer, None) is True
    assert _window_matches_app("Program Manager", "Progman", "explorer.exe", explorer, None) is False


def test_task_e_friendly_errors_placeholder_guard_debug_and_audit_log(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from security.audit import AuditLogger, verify_audit_log

    caplog.set_level(logging.DEBUG, logger="agents.system_agent")
    audit = AuditLogger(tmp_path / "audit.jsonl")
    agent, state = _make_agent(tmp_path)
    assert "notepad" in agent.allowlist.apps
    orch = Orchestrator([agent], gate=PermissionGate(audit_logger=audit), audit_logger=audit)
    high = VerificationResult(verified=True, score=0.85, threshold=0.20, high_confidence=True)

    # Empty / placeholder / pronoun app slots must never hit allowlist check.
    for placeholder in ("", "that app", "the app", "it", "that"):
        res_ph = agent.run({"app": placeholder}, _ctx("system_open_app", f"open {placeholder}"))
        assert res_ph.success is False
        assert res_ph.message == "Which app do you mean?"
        assert "allowlist" not in res_ph.message.lower()

    # Unknown app returns friendly message; technical detail stays in DEBUG log & audit record.
    res_unknown = orch.dispatch(
        "system_open_app",
        {"app": "GhostApp"},
        _ctx("system_open_app", "open GhostApp"),
        high,
    )
    assert res_unknown is not None and res_unknown.success is False
    assert res_unknown.message == "I couldn't find an app called GhostApp."
    assert "allowlist" not in res_unknown.message.lower()
    assert state["opened"] == []
    assert any(
        "not on allowlist" in rec.getMessage() and rec.levelno == logging.DEBUG
        for rec in caplog.records
    )

    audit_text = audit.path.read_text(encoding="utf-8")
    assert "not_on_allowlist" in audit_text
    assert verify_audit_log(audit.path).valid is True
