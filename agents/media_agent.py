"""Media agent: Windows media key controls and allowlisted YouTube / YouTube Music search."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time
from typing import Any, Callable
from urllib.parse import quote_plus, urlparse

import yaml

from agents.media_resolver import (
    ResolveResult,
    VideoCandidate,
    VideoResolver,
    build_allowlisted_watch_url,
)
from agents.system_agent import (
    _SHELL_IDE_HOSTS,
    _default_get_mute,
    _default_get_volume,
    _default_set_mute,
    _default_set_volume,
    _scan_shortcut_dirs,
)
from agents.web_client import sanitize_untrusted_text
from core.config import MediaAgentConfig
from kb.store import KnowledgeBase
from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel
from orchestrator.context import ContextMemory, MediaResultSession

logger = logging.getLogger(__name__)

# Windows virtual-key codes for hardware/system media control.
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY_PAUSE = 0xB3
_KEYEVENTF_KEYUP = 0x0002

_SERVICE_LABELS: dict[str, str] = {
    "youtube": "YouTube",
    "youtube_music": "YouTube Music",
    "spotify": "Spotify",
}
_RESULT_CHOICE_INDICES: dict[str, int] = {
    "first": 0,
    "1st": 0,
    "1": 0,
    "second": 1,
    "2nd": 1,
    "2": 1,
    "third": 2,
    "3rd": 2,
    "3": 2,
    "fourth": 3,
    "4th": 3,
    "4": 3,
    "fifth": 4,
    "5th": 4,
    "5": 4,
}
_BROWSER_PROCESSES = frozenset(
    {"chrome.exe", "msedge.exe", "msedgewebview2.exe", "firefox.exe", "brave.exe", "opera.exe"}
)
_CHROME_APP_CLASS_NAME = "Chrome_WidgetWin_1"
_BLOCKED_BROWSER_TITLE_SUFFIXES = (
    " - google chrome",
    " - microsoft edge",
    " - brave",
)
_VAGUE_PLAY_QUERIES = frozenset(
    {
        "the song",
        "a song",
        "the first song",
        "something",
        "music",
    }
)
_GENERIC_BARE_PLAY_QUERIES = frozenset(
    {
        "",
        "audio",
        "songs",
        "some music",
        "some relaxing music",
        "a calm song track",
        "relaxing song track",
        "playback",
        "media",
        "it",
        "that",
    }
)
_CHOICE_ORDINALS: dict[str, int] = {
    "first": 0,
    "the first": 0,
    "the first one": 0,
    "first one": 0,
    "1st": 0,
    "1": 0,
    "one": 0,
    "second": 1,
    "the second": 1,
    "the second one": 1,
    "second one": 1,
    "2nd": 1,
    "2": 1,
    "two": 1,
    "third": 2,
    "the third": 2,
    "the third one": 2,
    "third one": 2,
    "3rd": 2,
    "3": 2,
    "three": 2,
}


@dataclass(frozen=True)
class MediaAllowlist:
    """Explicit URL hosts, schemes, watch templates, and search URL templates for MediaAgent."""

    allowed_url_hosts: frozenset[str]
    allowed_uri_schemes: frozenset[str]
    search_templates: dict[str, str]
    watch_templates: dict[str, str] = field(
        default_factory=lambda: {
            "youtube": "https://www.youtube.com/watch?v={video_id}",
            "youtube_music": "https://music.youtube.com/watch?v={video_id}",
        }
    )


def load_media_allowlist(path: Path) -> MediaAllowlist:
    """Load the 'media' section from config/allowlist.yaml without modifying other sections."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Allowlist file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Root of {resolved} must be a mapping.")

    media_raw = raw.get("media") or {}
    if not isinstance(media_raw, dict):
        raise ValueError(f"Section 'media' in {resolved} must be a mapping.")

    hosts = frozenset(
        str(h).strip().lower()
        for h in (media_raw.get("allowed_url_hosts") or [])
        if str(h).strip()
    )
    schemes = frozenset(
        str(s).strip().lower()
        for s in (media_raw.get("allowed_uri_schemes") or ["https"])
        if str(s).strip()
    )
    templates_raw = media_raw.get("search_templates") or {}
    if not isinstance(templates_raw, dict):
        raise ValueError(f"'media.search_templates' in {resolved} must be a mapping.")
    templates = {
        str(k).strip().lower(): str(v).strip()
        for k, v in templates_raw.items()
        if str(k).strip() and str(v).strip()
    }
    watch_raw = media_raw.get("watch_templates") or {
        "youtube": "https://www.youtube.com/watch?v={video_id}",
        "youtube_music": "https://music.youtube.com/watch?v={video_id}",
    }
    if not isinstance(watch_raw, dict):
        raise ValueError(f"'media.watch_templates' in {resolved} must be a mapping.")
    watch_templates = {
        str(k).strip().lower(): str(v).strip()
        for k, v in watch_raw.items()
        if str(k).strip() and str(v).strip()
    }

    return MediaAllowlist(
        allowed_url_hosts=hosts,
        allowed_uri_schemes=schemes,
        search_templates=templates,
        watch_templates=watch_templates,
    )


def build_allowlisted_search_url(
    service: str,
    query: str,
    allowlist: MediaAllowlist,
) -> str:
    """Validate service template against MediaAllowlist and return a safe URL-encoded URL."""
    clean_service = service.strip().lower()
    clean_query = " ".join(query.strip().split())
    if not clean_query:
        raise ValueError("Please say what song, video, or artist you want to play or search.")

    template = allowlist.search_templates.get(clean_service)
    if not template:
        raise ValueError(f"Media service '{service}' is not allowlisted.")

    encoded = quote_plus(clean_query)
    target_url = template.replace("{query}", encoded)
    parsed = urlparse(target_url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()

    if scheme not in allowlist.allowed_uri_schemes:
        raise PermissionError(f"URI scheme '{scheme}' is not allowlisted for MediaAgent.")
    if host not in allowlist.allowed_url_hosts:
        raise PermissionError(f"Host '{host}' is not allowlisted for MediaAgent.")
    return target_url


def _default_send_media_key(vk_code: int) -> None:
    """Dispatch a Windows virtual media key press/release via user32.keybd_event."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("Windows user32 media keys are unavailable on this platform.")
    user32 = windll.user32
    user32.keybd_event(int(vk_code), 0, 0, 0)
    user32.keybd_event(int(vk_code), 0, _KEYEVENTF_KEYUP, 0)


def _default_open_target(url: str) -> None:
    """Open an allowlisted URL directly via os.startfile (no subprocess or shell strings)."""
    startfile = getattr(os, "startfile", None)
    if startfile is None:
        raise RuntimeError("os.startfile is unavailable on this platform.")
    startfile(url)


@dataclass(frozen=True)
class MediaAppTarget:
    """Resolved local desktop PWA/browser launch configuration from a Windows shortcut."""

    service: str
    exe_path: Path
    fixed_args: tuple[str, ...] = ()
    app_id: str | None = None
    source: str = "shortcut"


@dataclass(frozen=True)
class TrackedMediaWindow:
    """Tracked top-level window opened by Swiby for single-window playback & close."""

    service: str
    hwnd: int
    pid: int
    exe_name: str
    app_id: str | None = None
    url: str = ""


def _program_files_roots() -> tuple[Path, ...]:
    roots: list[Path] = []
    for env_key in ("ProgramFiles", "ProgramFiles(x86)", "PROGRAMW6432"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                roots.append(Path(raw).resolve())
            except OSError:
                continue
    return tuple(roots)


def _is_under_program_files(candidate: Path) -> bool:
    """Return True only when candidate is a real file located under Program Files."""
    try:
        resolved = candidate.resolve()
    except OSError:
        return False
    if not resolved.exists() or not resolved.is_file():
        return False
    norm_target = os.path.normcase(str(resolved))
    for root in _program_files_roots():
        norm_root = os.path.normcase(str(root))
        try:
            if os.path.commonpath([norm_target, norm_root]) == norm_root and norm_target != norm_root:
                return True
        except ValueError:
            continue
    return False


def _resolve_chrome_proxy_exe(target_path: Path) -> Path | None:
    """Resolve chrome_proxy.exe -> sibling chrome.exe ONLY when chrome.exe is real under Program Files."""
    low_name = target_path.name.lower()
    if low_name == "chrome_proxy.exe":
        sibling = target_path.parent / "chrome.exe"
        if _is_under_program_files(sibling):
            return sibling.resolve()
        return None
    if low_name in {"chrome.exe", "msedge.exe"}:
        if _is_under_program_files(target_path):
            return target_path.resolve()
        return None
    return None


def _parse_shortcut_fixed_args(raw_args: str) -> tuple[tuple[str, ...], str | None]:
    """Extract only static profile args and optional app-id from a local .lnk Arguments string."""
    if not raw_args.strip():
        return (), None
    tokens = shlex.split(raw_args, posix=False)
    fixed: list[str] = []
    app_id: str | None = None
    for tok in tokens:
        clean = tok.strip().strip('"')
        low = clean.lower()
        if low.startswith("--profile-directory="):
            fixed.append(clean)
        elif low.startswith("--app-id="):
            app_id = clean.split("=", 1)[1].strip() or None
    return tuple(fixed), app_id


def discover_media_app_target(service: str) -> MediaAppTarget | None:
    """Inspect Desktop and Start Menu shortcuts read-only for YouTube / YouTube Music."""
    clean_svc = service.strip().lower()
    target_names = (
        ("youtube music",)
        if clean_svc == "youtube_music"
        else ("youtube",)
        if clean_svc == "youtube"
        else ()
    )
    if not target_names:
        return None

    roots: list[Path] = []
    for candidate in (
        Path.home() / "Desktop",
        Path(os.environ.get("PUBLIC", "")) / "Desktop" if os.environ.get("PUBLIC") else None,
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if os.environ.get("APPDATA")
        else None,
        Path(os.environ.get("ProgramData", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if os.environ.get("ProgramData")
        else None,
    ):
        if candidate is not None and candidate.exists():
            roots.append(candidate)

    if not roots:
        return None

    shortcuts = _scan_shortcut_dirs(tuple(roots), frozenset({".lnk"}), recursive=True)
    for display_name, lnk_path in shortcuts:
        if display_name.strip().lower() not in target_names:
            continue
        try:
            import win32com.client

            sc = win32com.client.Dispatch("WScript.Shell").CreateShortcut(str(lnk_path))
            raw_target = str(getattr(sc, "Targetpath", "") or "").strip()
            raw_args = str(getattr(sc, "Arguments", "") or "").strip()
        except Exception:
            continue
        if not raw_target:
            continue
        resolved_exe = _resolve_chrome_proxy_exe(Path(raw_target))
        if resolved_exe is None:
            continue
        fixed_args, app_id = _parse_shortcut_fixed_args(raw_args)
        logger.debug(
            "Resolved media shortcut target service=%s exe=%r args=%r",
            clean_svc,
            str(resolved_exe),
            fixed_args,
        )
        return MediaAppTarget(
            service=clean_svc,
            exe_path=resolved_exe,
            fixed_args=fixed_args,
            app_id=app_id,
            source="shortcut",
        )
    return None


def _default_popen(argv: list[str]) -> subprocess.Popen[Any]:
    """Launch allowlisted media target strictly with shell=False and list arguments."""
    return subprocess.Popen(argv, shell=False)


def _list_visible_windows() -> dict[int, tuple[str, str, int, str]]:
    """Enumerate visible top-level windows -> {hwnd: (title, class_name, pid, proc_name)}."""
    out: dict[int, tuple[str, str, int, str]] = {}
    try:
        import psutil
        import win32gui
        import win32process
    except ImportError:
        return out

    def _visit(hwnd: int, _extra: Any) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            class_name = win32gui.GetClassName(hwnd) or ""
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = ""
            if pid:
                try:
                    proc_name = psutil.Process(pid).name() or ""
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    proc_name = ""
            out[int(hwnd)] = (title, class_name, int(pid), proc_name)
        except Exception:
            pass
        return True

    try:
        win32gui.EnumWindows(_visit, None)
    except Exception:
        return out
    return out


def _default_snapshot_hwnds() -> set[int]:
    return set(_list_visible_windows().keys())


def _is_blocked_browser_tab_title(title: str) -> bool:
    """Return True if title belongs to a regular multi-tab browser window, never an app window."""
    low = title.strip().lower()
    return low.endswith(_BLOCKED_BROWSER_TITLE_SUFFIXES)


def _cmdline_has_appid(pid: int, app_id: str | None) -> bool | None:
    """Check process cmdline for --app-id=<id>; return None on AccessDenied/unreadable."""
    if not app_id or pid <= 0:
        return False
    expected = f"--app-id={app_id.strip().lower()}"
    try:
        import psutil

        cmdline = psutil.Process(pid).cmdline()
    except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
        return None
    except Exception:
        return None
    return any(expected == tok.strip().strip('"').lower() for tok in cmdline)


def _title_matches_service(title: str, service: str) -> bool:
    """Match standalone YouTube / YouTube Music window titles safely (excludes browser tab suffixes)."""
    low = title.strip().lower()
    if not low or _is_blocked_browser_tab_title(low):
        return False
    if service == "youtube_music":
        return low == "youtube music" or low.endswith(" - youtube music")
    if service == "youtube":
        if "youtube music" in low:
            return False
        return low == "youtube" or low.endswith(" - youtube")
    return False


def _default_track_new_windows(
    proc: Any,
    service: str,
    target: MediaAppTarget,
    before_hwnds: set[int],
    *,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.25,
) -> list[TrackedMediaWindow]:
    """Track new Chrome app windows by HWND diff (works even when Popen hands off to running Chrome)."""
    _ = proc
    expected_exe = target.exe_path.name.lower()
    interval = max(0.01, float(poll_interval_s))
    attempts = max(1, math.ceil(float(timeout_s) / interval))

    for idx in range(attempts):
        current = _list_visible_windows()
        matched: list[TrackedMediaWindow] = []
        for hwnd, (title, class_name, pid, proc_name) in current.items():
            if hwnd in before_hwnds:
                continue
            if proc_name.lower() in _SHELL_IDE_HOSTS or proc_name.lower() == "notepad.exe":
                continue
            if proc_name and proc_name.lower() != expected_exe:
                continue
            if class_name != _CHROME_APP_CLASS_NAME:
                continue
            if not _title_matches_service(title, service):
                continue
            matched.append(
                TrackedMediaWindow(
                    service=service,
                    hwnd=hwnd,
                    pid=pid,
                    exe_name=proc_name or target.exe_path.name,
                    app_id=target.app_id,
                )
            )
        if matched:
            return matched
        if idx + 1 < attempts:
            time.sleep(interval)
    return []


def _default_find_untracked_windows(
    service: str,
    target: MediaAppTarget | None = None,
    *,
    exclude_hwnds: set[int] | None = None,
) -> list[TrackedMediaWindow]:
    """Find visible standalone Chrome app windows matching service (excludes normal browser tabs)."""
    excluded = exclude_hwnds or set()
    expected_exe = target.exe_path.name.lower() if target is not None else "chrome.exe"
    matches: list[TrackedMediaWindow] = []
    for hwnd, (title, class_name, pid, proc_name) in _list_visible_windows().items():
        if hwnd in excluded or not title:
            continue
        if proc_name.lower() in _SHELL_IDE_HOSTS or proc_name.lower() == "notepad.exe":
            continue
        if _is_blocked_browser_tab_title(title):
            continue
        if class_name and class_name != _CHROME_APP_CLASS_NAME:
            continue
        if proc_name and proc_name.lower() != expected_exe:
            continue
        title_ok = _title_matches_service(title, service)
        appid_ok = False
        if not title_ok and target is not None and target.app_id and proc_name.lower() == expected_exe:
            appid_ok = _cmdline_has_appid(pid, target.app_id) is True
        if title_ok or appid_ok:
            matches.append(
                TrackedMediaWindow(
                    service=service,
                    hwnd=hwnd,
                    pid=pid,
                    exe_name=proc_name or expected_exe,
                    app_id=target.app_id if target is not None else None,
                )
            )
    return matches


def _default_close_hwnds_and_wait(
    windows: list[TrackedMediaWindow],
    *,
    wait_s: float = 2.0,
    poll_interval_s: float = 0.1,
) -> tuple[list[TrackedMediaWindow], list[TrackedMediaWindow]]:
    """Post WM_CLOSE to exact HWNDs and wait up to wait_s until IsWindow is False."""
    if not windows:
        return [], []
    try:
        import win32con
        import win32gui
    except ImportError:
        return [], list(windows)

    dedup: dict[int, TrackedMediaWindow] = {}
    for w in windows:
        dedup.setdefault(int(w.hwnd), w)

    posted: list[TrackedMediaWindow] = []
    already_gone: list[TrackedMediaWindow] = []
    for hwnd, win in dedup.items():
        try:
            if not win32gui.IsWindow(hwnd):
                already_gone.append(win)
                continue
            title = win32gui.GetWindowText(hwnd) or ""
            if _is_blocked_browser_tab_title(title):
                continue
            if title and not _title_matches_service(title, win.service):
                continue
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
            posted.append(win)
        except Exception:
            already_gone.append(win)

    if not posted:
        return already_gone, []

    deadline = time.monotonic() + max(0.05, float(wait_s))
    remaining = list(posted)
    while remaining and time.monotonic() < deadline:
        next_remaining: list[TrackedMediaWindow] = []
        for win in remaining:
            try:
                if win32gui.IsWindow(win.hwnd):
                    next_remaining.append(win)
            except Exception:
                pass
        remaining = next_remaining
        if remaining:
            time.sleep(min(poll_interval_s, max(0.01, deadline - time.monotonic())))

    # Final check at deadline.
    still_open: list[TrackedMediaWindow] = []
    for win in remaining:
        try:
            if win32gui.IsWindow(win.hwnd):
                still_open.append(win)
        except Exception:
            pass

    still_hwnds = {w.hwnd for w in still_open}
    closed = [w for w in posted if w.hwnd not in still_hwnds]
    return closed, still_open


def _default_close_tracked_window(win: TrackedMediaWindow) -> bool:
    """Close only the exact Swiby-tracked HWND via WM_CLOSE (never terminates the browser)."""
    closed, still_open = _default_close_hwnds_and_wait([win], wait_s=0.5)
    return bool(closed) and not still_open


def _default_close_matching_window(
    service: str,
    target: MediaAppTarget | None = None,
) -> int:
    """Fallback close: match visible windows ending with '- YouTube'/'- YouTube Music' or shortcut app-id."""
    matches = _default_find_untracked_windows(service, target)
    if not matches:
        return 0
    closed, _ = _default_close_hwnds_and_wait(matches, wait_s=1.0)
    return len(closed)


def _default_verify_media_window(
    service: str,
    attempts: int = 12,
    sleep_s: float = 0.25,
) -> bool:
    """Check if the YouTube / YouTube Music window or host browser process is active."""
    import psutil

    keywords = (
        ("youtube music",)
        if service == "youtube_music"
        else ("youtube",)
    )

    def _probe_once() -> bool:
        try:
            import win32gui
            import win32process

            matched = False

            def _visit(hwnd: int, _extra: Any) -> bool:
                nonlocal matched
                if matched:
                    return False
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                title = (win32gui.GetWindowText(hwnd) or "").lower()
                if any(kw in title for kw in keywords):
                    matched = True
                    return False
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid:
                    try:
                        pname = (psutil.Process(pid).name() or "").lower()
                        if pname in _BROWSER_PROCESSES and title:
                            # Browser open; keep scanning in case titled window appears,
                            # fallback handled below if needed.
                            pass
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                return True

            win32gui.EnumWindows(_visit, None)
            if matched:
                return True
        except Exception:
            pass

        for proc in psutil.process_iter(["name"]):
            try:
                if (proc.info.get("name") or "").lower() in _BROWSER_PROCESSES:
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return False

    for idx in range(max(1, attempts)):
        if _probe_once():
            return True
        if idx + 1 < attempts:
            time.sleep(sleep_s)
    return _probe_once()


@dataclass
class MediaActions:
    """Injectable media OS backends for isolated unit testing."""

    send_key_fn: Callable[[int], None] = lambda vk: _default_send_media_key(vk)
    open_target_fn: Callable[[str], None] = _default_open_target
    popen_fn: Callable[[list[str]], Any] = lambda argv: _default_popen(argv)
    find_shortcut_fn: Callable[[str], MediaAppTarget | None] = (
        lambda svc: discover_media_app_target(svc)
    )
    snapshot_windows_fn: Callable[[], set[int]] = lambda: _default_snapshot_hwnds()
    track_windows_fn: Callable[[Any, str, MediaAppTarget, set[int], float], list[TrackedMediaWindow]] = (
        lambda proc, svc, target, before, timeout_s=5.0: _default_track_new_windows(
            proc, svc, target, before, timeout_s=timeout_s
        )
    )
    find_untracked_windows_fn: Callable[[str, MediaAppTarget | None, set[int]], list[TrackedMediaWindow]] = (
        lambda svc, target=None, exclude=None: _default_find_untracked_windows(
            svc, target, exclude_hwnds=exclude
        )
    )
    close_hwnds_and_wait_fn: Callable[
        [list[TrackedMediaWindow], float], tuple[list[TrackedMediaWindow], list[TrackedMediaWindow]]
    ] = lambda wins, wait_s=2.0: _default_close_hwnds_and_wait(wins, wait_s=wait_s)
    close_tracked_window_fn: Callable[[TrackedMediaWindow], bool] = (
        lambda win: _default_close_tracked_window(win)
    )
    close_matching_window_fn: Callable[[str, MediaAppTarget | None], int] = (
        lambda svc, target=None: _default_close_matching_window(svc, target)
    )
    verify_window_fn: Callable[[str], bool] | None = None
    get_volume_fn: Callable[[], int] = _default_get_volume
    set_volume_fn: Callable[[int], int] = _default_set_volume
    get_mute_fn: Callable[[], bool] | None = None
    set_mute_fn: Callable[[bool], bool] = _default_set_mute


class MediaAgent(Agent):
    """Medium-risk Windows media control, watch URL playback, and search agent."""

    name = "media"
    risk_level: RiskLevel = "medium"
    retryable: bool = False
    intents = (
        "media_play",
        "media_pause",
        "media_next",
        "media_previous",
        "media_volume",
        "media_play_youtube",
        "media_search_youtube",
        "media_play_youtube_music",
        "media_search_youtube_music",
        "media_play_spotify",
        "media_search_spotify",
        "media_play_result_choice",
        "media_close",
    )

    def __init__(
        self,
        config: MediaAgentConfig,
        allowlist: MediaAllowlist | None = None,
        actions: MediaActions | None = None,
        risk_level: RiskLevel = "medium",
        printer: Callable[[str], None] = print,
        kb: KnowledgeBase | None = None,
        resolver: VideoResolver | None = None,
        context_memory: ContextMemory | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.risk_level = risk_level
        self._config = config
        self._allowlist = (
            allowlist if allowlist is not None else load_media_allowlist(config.allowlist_path)
        )
        if actions is not None:
            self._actions = actions
            self._uses_default_launcher = actions.open_target_fn is _default_open_target
        else:
            self._actions = MediaActions(open_target_fn=_default_open_target)
            self._uses_default_launcher = True
        self._print = printer
        self._playback_state: str = "unknown"
        self._pending_play: tuple[str, tuple[str, ...]] | None = None
        self._pending_query_slot: tuple[str | None, float] | None = None
        self._clock = clock_fn if clock_fn is not None else time.monotonic
        self._context_memory = context_memory
        self._local_session: MediaResultSession | None = None
        self._tracked_windows: list[TrackedMediaWindow] = []
        self._track_lock = threading.Lock()
        self._track_thread: threading.Thread | None = None
        self._last_targets: dict[str, MediaAppTarget] = {}
        self._last_opened_in_default_browser: dict[str, bool] = {}
        self._resolver = (
            resolver
            if resolver is not None
            else VideoResolver(
                config,
                allowed_hosts=self._allowlist.allowed_url_hosts,
                allowed_schemes=self._allowlist.allowed_uri_schemes,
                watch_templates=self._allowlist.watch_templates,
                kb=kb,
            )
        )

    @staticmethod
    def _label_for_service(service_key: str) -> str:
        key = service_key.strip().lower()
        if key in _SERVICE_LABELS:
            return _SERVICE_LABELS[key]
        return key.replace("_", " ").title()

    def _available_services(self) -> tuple[str, ...]:
        watch_keys = tuple(
            k for k in self._allowlist.watch_templates.keys() if k in self._allowlist.search_templates
        )
        if watch_keys:
            return watch_keys
        return tuple(self._allowlist.search_templates.keys())

    def _store_media_session(
        self,
        *,
        service: str,
        query: str,
        candidates: tuple[VideoCandidate, ...],
        current_index: int,
    ) -> None:
        ttl = float(self._config.media_session_ttl_seconds)
        if self._context_memory is not None:
            self._context_memory.set_media_session(
                service=service,
                query=query,
                candidates=candidates,
                current_index=current_index,
                ttl_s=ttl,
            )
        self._local_session = MediaResultSession(
            service=service,
            query=query,
            candidates=tuple(candidates[:5]),
            current_index=current_index,
            expires_at=self._clock() + ttl,
        )

    def _get_active_media_session(self) -> MediaResultSession | None:
        if self._context_memory is not None:
            mem_session = self._context_memory.get_active_media_session()
            if mem_session is not None:
                return mem_session
            self._local_session = None
            return None
        session = self._local_session
        if session is None:
            return None
        if self._clock() > session.expires_at:
            self._local_session = None
            return None
        return session

    def _format_service_prompt(self, services: tuple[str, ...]) -> str:
        labels = [self._label_for_service(svc) for svc in services]
        if not labels:
            return "Which media app should I use?"
        if len(labels) == 1:
            return f"Should I play that on {labels[0]}?"
        if len(labels) == 2:
            return f"{labels[0]} or {labels[1]}?"
        return f"{', '.join(labels[:-1])}, or {labels[-1]}?"

    @staticmethod
    def _is_vague_query(query: str) -> bool:
        clean = " ".join(query.strip().lower().strip(".,!?").split())
        return clean in _VAGUE_PLAY_QUERIES

    def has_pending_query_clarification(self) -> bool:
        """Return True while waiting (~30s) for a song/artist answer to 'Which song or artist?'."""
        if self._pending_query_slot is None:
            return False
        _, expires_at = self._pending_query_slot
        if self._clock() > expires_at:
            self._pending_query_slot = None
            return False
        return True

    def clear_pending_query_clarification(self) -> None:
        """Clear any pending song/artist clarification slot."""
        self._pending_query_slot = None

    def consume_pending_query_clarification(self) -> tuple[str | None, bool]:
        """Return (saved_service, was_active) and clear the slot cleanly."""
        if not self.has_pending_query_clarification() or self._pending_query_slot is None:
            return None, False
        svc, _ = self._pending_query_slot
        self._pending_query_slot = None
        return svc, True

    def _set_pending_query_slot(self, service: str | None) -> None:
        self._pending_query_slot = (
            service,
            self._clock() + float(self._config.clarification_ttl_seconds),
        )

    def wait_for_tracking(self, timeout: float = 1.0) -> bool:
        """Wait briefly for the background window-diff tracker thread to finish."""
        with self._track_lock:
            t = self._track_thread
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    @property
    def tracked_windows(self) -> tuple[TrackedMediaWindow, ...]:
        """Currently tracked Swiby-launched media windows."""
        with self._track_lock:
            return tuple(self._tracked_windows)

    def has_pending_play_choice(self) -> bool:
        """Return True when waiting for user to select an allowlisted media app for a song."""
        return self._pending_play is not None

    def clear_pending_play_choice(self) -> None:
        """Clear pending media-service clarification state."""
        self._pending_play = None

    def resolve_pending_service_choice(self, answer: str) -> tuple[str, str] | None:
        """Match 'YouTube', 'YouTube Music', 'the first one', etc. against allowlisted choices."""
        if self._pending_play is None:
            return None
        query, services = self._pending_play
        clean = " ".join(answer.strip().lower().strip(".,!?").split())
        if not clean:
            return None

        if clean in _CHOICE_ORDINALS:
            idx = _CHOICE_ORDINALS[clean]
            if 0 <= idx < len(services):
                self._pending_play = None
                return services[idx], query

        # Check longest service label first so "youtube music" matches before "youtube".
        ranked = sorted(
            services,
            key=lambda svc: len(self._label_for_service(svc)),
            reverse=True,
        )
        for svc in ranked:
            label_l = self._label_for_service(svc).lower()
            raw_l = svc.replace("_", " ").lower()
            if clean == label_l or clean == raw_l or label_l in clean or raw_l in clean:
                self._pending_play = None
                return svc, query

        return None

    def _emit_terminal(
        self,
        action: str,
        target: str,
        url: str = "",
        extra: str = "",
    ) -> None:
        url_part = f" url={url}" if url else ""
        extra_part = f" {extra}" if extra else ""
        self._print(f"[Swiby Media] action={action} target={target}{url_part}{extra_part}")

    def _check_window(self, service: str) -> tuple[bool, str]:
        label = _SERVICE_LABELS.get(service, service)
        if self._actions.verify_window_fn is not None:
            ok = self._actions.verify_window_fn(service)
        elif self._uses_default_launcher:
            ok = _default_verify_media_window(
                service,
                attempts=self._config.verify_attempts,
                sleep_s=self._config.verify_sleep_s,
            )
        else:
            return True, "unverified_mock"

        if not ok:
            return False, f"Could not verify {label} window appeared."
        return True, "ok"

    def _close_previous_windows(
        self,
        service: str,
        *,
        respect_replace_flag: bool = True,
    ) -> tuple[int, bool, tuple[str, ...]]:
        """Close tracked + optional untracked matching windows before new launch.

        Returns (windows_closed, any_still_open, untracked_services_closed).
        """
        if respect_replace_flag and not self._config.replace_previous_window:
            return 0, False, ()

        self.wait_for_tracking(timeout=0.5)
        target_services = (
            ("youtube", "youtube_music")
            if self._config.single_playback
            else (service,)
        )

        with self._track_lock:
            tracked_matches = [
                w for w in self._tracked_windows if w.service in target_services
            ]
            other_tracked = [
                w for w in self._tracked_windows if w.service not in target_services
            ]
        tracked_hwnds = {w.hwnd for w in tracked_matches}

        untracked_matches: list[TrackedMediaWindow] = []
        if self._config.close_untracked_matches:
            seen_hwnds = set(tracked_hwnds)
            for svc in target_services:
                target = self._last_targets.get(svc) or self._actions.find_shortcut_fn(svc)
                for win in self._actions.find_untracked_windows_fn(svc, target, seen_hwnds):
                    if win.hwnd not in seen_hwnds:
                        seen_hwnds.add(win.hwnd)
                        untracked_matches.append(win)

        to_close = tracked_matches + untracked_matches
        if not to_close:
            return 0, False, ()

        closed, still_open = self._actions.close_hwnds_and_wait_fn(
            to_close, float(self._config.window_close_wait_seconds)
        )
        still_hwnds = {w.hwnd for w in still_open}
        untracked_closed_svcs = tuple(
            dict.fromkeys(w.service for w in untracked_matches if w.hwnd not in still_hwnds)
        )

        with self._track_lock:
            self._tracked_windows = other_tracked + still_open

        return len(closed), bool(still_open), untracked_closed_svcs

    def _launch_app_or_browser(
        self,
        service: str,
        url: str,
    ) -> tuple[bool, int, bool, tuple[str, ...], int]:
        """Close previous windows, launch desktop app window via Popen, start bg tracker.

        Returns (used_default_browser, windows_closed, prev_still_open, untracked_closed_svcs, launch_ms).
        """
        t0 = time.perf_counter()
        windows_closed, prev_still_open, untracked_closed_svcs = self._close_previous_windows(
            service, respect_replace_flag=True
        )
        target = self._actions.find_shortcut_fn(service)
        if target is None:
            self._actions.open_target_fn(url)
            self._last_opened_in_default_browser[service] = True
            launch_ms = int(round((time.perf_counter() - t0) * 1000.0))
            logger.info(
                "Media launch finished: service=%s tracked=False windows_closed=%d launch_ms=%d fallback_browser=True",
                service,
                windows_closed,
                launch_ms,
            )
            return True, windows_closed, prev_still_open, untracked_closed_svcs, launch_ms

        argv = [str(target.exe_path), *target.fixed_args, f"--app={url}"]
        logger.debug("Launching media app exe=%r args=%r", str(target.exe_path), list(target.fixed_args))
        before_hwnds = self._actions.snapshot_windows_fn()
        proc = self._actions.popen_fn(argv)
        self._last_targets[service] = target
        self._last_opened_in_default_browser[service] = False

        def _bg_track() -> None:
            t_track0 = time.perf_counter()
            try:
                found = self._actions.track_windows_fn(
                    proc,
                    service,
                    target,
                    before_hwnds,
                    float(self._config.window_track_timeout_seconds),
                )
            except Exception:
                found = []
            with self._track_lock:
                self._tracked_windows = [
                    TrackedMediaWindow(
                        service=w.service,
                        hwnd=w.hwnd,
                        pid=w.pid,
                        exe_name=w.exe_name,
                        app_id=w.app_id,
                        url=url,
                    )
                    for w in found
                ]
            track_ms = int(round((time.perf_counter() - t_track0) * 1000.0))
            logger.info(
                "Media window tracking finished: service=%s tracked=%s tracked_count=%d track_ms=%d",
                service,
                bool(found),
                len(found),
                track_ms,
            )

        bg = threading.Thread(target=_bg_track, name="swiby-media-track", daemon=True)
        with self._track_lock:
            self._track_thread = bg
        bg.start()

        launch_ms = int(round((time.perf_counter() - t0) * 1000.0))
        logger.info(
            "Media launch finished: service=%s tracked=pending windows_closed=%d launch_ms=%d",
            service,
            windows_closed,
            launch_ms,
        )
        return False, windows_closed, prev_still_open, untracked_closed_svcs, launch_ms

    def _open_candidate_watch(
        self,
        *,
        service: str,
        query: str,
        candidates: tuple[VideoCandidate, ...],
        index: int,
        provider: str,
        cached: bool = False,
        stale: bool = False,
    ) -> AgentResult:
        label = _SERVICE_LABELS.get(service, service)
        cand = candidates[index]
        try:
            watch_url = build_allowlisted_watch_url(
                service,
                cand.video_id,
                allowed_hosts=self._allowlist.allowed_url_hosts,
                allowed_schemes=self._allowlist.allowed_uri_schemes,
                watch_templates=self._allowlist.watch_templates,
            )
            (
                used_browser_fallback,
                windows_closed,
                prev_still_open,
                untracked_closed_svcs,
                launch_ms,
            ) = self._launch_app_or_browser(service, watch_url)
        except Exception as exc:
            return AgentResult(
                False,
                f"Could not open {label}: {exc}",
                {"service": service, "_non_retryable": True},
            )

        self._store_media_session(
            service=service,
            query=query,
            candidates=candidates,
            current_index=index,
        )
        safe_title = sanitize_untrusted_text(cand.title, 160)
        safe_channel = sanitize_untrusted_text(cand.channel, 120)
        self._emit_terminal(
            f"play_{service}",
            label,
            watch_url,
            extra=(
                f"title={safe_title!r} channel={safe_channel!r} "
                f"short={cand.short_status} live={cand.live_status} "
                f"cached={cached} windows_closed={windows_closed} "
                f"launch_ms={launch_ms} fallback_browser={used_browser_fallback}"
            ),
        )

        has_verifier = (
            self._actions.verify_window_fn is not None
            or self._uses_default_launcher
        )
        verify_cb = (
            (lambda _res, svc=service: self._check_window(svc))
            if has_verifier
            else None
        )

        notes: list[str] = []
        if prev_still_open:
            notes.append("The previous window is still open.")
        for closed_svc in untracked_closed_svcs:
            closed_label = _SERVICE_LABELS.get(closed_svc, closed_svc)
            notes.append(f"Closed the previous {closed_label} window.")
        notes.append(f"Playing {safe_title} by {safe_channel}.")
        if cand.metadata_unknown:
            notes.append("Shorts or live status is unknown because duration or live metadata was missing.")
        if cached and stale:
            notes.append("Used offline cache.")
        if used_browser_fallback:
            notes.append("I opened it in your default browser, so I may not be able to close it.")
        spoken = " ".join(notes)

        return AgentResult(
            True,
            spoken,
            {
                "service": service,
                "target": label,
                "query": query,
                "video_id": cand.video_id,
                "title": safe_title,
                "channel": safe_channel,
                "short_status": cand.short_status,
                "live_status": cand.live_status,
                "metadata_unknown": cand.metadata_unknown,
                "cached": cached,
                "stale": stale,
                "used_default_browser": used_browser_fallback,
                "windows_closed": windows_closed,
                "previous_still_open": prev_still_open,
                "untracked_closed_services": untracked_closed_svcs,
                "launch_ms": launch_ms,
                "url": watch_url,
                "media_session_candidates": candidates,
                "media_session_index": index,
                "_non_retryable": True,
            },
            verify_fn=verify_cb,
        )

    def _handle_close(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        raw_svc = str(params.get("service", "")).strip().lower()
        self.wait_for_tracking(timeout=0.5)
        if raw_svc == "youtube music":
            service = "youtube_music"
        elif raw_svc == "youtube":
            service = "youtube"
        else:
            with self._track_lock:
                first_tracked = self._tracked_windows[0].service if self._tracked_windows else None
            if first_tracked is not None:
                service = first_tracked
            else:
                norm = (context.normalized_transcript or context.raw_transcript or "").lower()
                service = "youtube_music" if "youtube music" in norm else "youtube"

        label = _SERVICE_LABELS.get(service, service)
        with self._track_lock:
            tracked_matches = [w for w in self._tracked_windows if w.service == service]
            other_tracked = [w for w in self._tracked_windows if w.service != service]

        seen = {w.hwnd for w in tracked_matches}
        target = self._last_targets.get(service) or self._actions.find_shortcut_fn(service)
        fallback_matches = self._actions.find_untracked_windows_fn(service, target, seen)
        all_matches = tracked_matches + fallback_matches
        if all_matches:
            closed, still_open = self._actions.close_hwnds_and_wait_fn(
                all_matches, float(self._config.window_close_wait_seconds)
            )
            with self._track_lock:
                self._tracked_windows = other_tracked + still_open
            if closed:
                self._emit_terminal(f"close_{service}", label)
                logger.info(
                    "Media window close: service=%s windows_closed=%d still_open=%d",
                    service,
                    len(closed),
                    len(still_open),
                )
                if still_open:
                    return AgentResult(
                        False,
                        f"The previous {label} window is still open.",
                        {"service": service, "windows_closed": len(closed), "_non_retryable": True},
                    )
                return AgentResult(
                    True,
                    f"Closed {label}.",
                    {"service": service, "windows_closed": len(closed), "_non_retryable": True},
                )
            return AgentResult(
                False,
                f"The previous {label} window is still open.",
                {"service": service, "windows_closed": 0, "_non_retryable": True},
            )

        if self._last_opened_in_default_browser.get(service):
            return AgentResult(
                False,
                f"I opened {label} in your default browser earlier, so I cannot close only that tab.",
                {"service": service, "_non_retryable": True},
            )
        return AgentResult(
            False,
            f"{label} does not appear to have a standalone window open.",
            {"service": service, "_non_retryable": True},
        )

    def _handle_result_choice(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        session = self._get_active_media_session()
        if session is None or not session.candidates:
            return AgentResult(
                False,
                "There are no active media results right now.",
                {"_non_retryable": True},
            )

        raw_choice = str(params.get("choice", "")).strip().lower()
        norm = (context.normalized_transcript or context.raw_transcript or "").strip().lower()
        if not raw_choice and ("another" in norm or "next" in norm):
            raw_choice = "next"

        if raw_choice in {"next", "another", ""}:
            target_idx = session.current_index + 1
        elif raw_choice in _RESULT_CHOICE_INDICES:
            target_idx = _RESULT_CHOICE_INDICES[raw_choice]
        else:
            return AgentResult(
                False,
                "I did not understand which result number to play.",
                {"_non_retryable": True},
            )

        if target_idx < 0 or target_idx >= len(session.candidates):
            return AgentResult(
                False,
                f"There are only {len(session.candidates)} resolved results for that search.",
                {"_non_retryable": True},
            )

        return self._open_candidate_watch(
            service=session.service,
            query=session.query,
            candidates=tuple(session.candidates),
            index=target_idx,
            provider="session",
        )

    def _handle_play(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        service_hint = str(params.get("service", "")).strip().lower()
        query = str(params.get("query", "")).strip()
        clean_norm = " ".join((context.normalized_transcript or "").strip().lower().strip(".,!?").split())

        if (
            self._is_vague_query(query)
            or (not query and clean_norm in {"play music", "play a song", "play the song", "play the first song", "play something"})
        ):
            self._pending_play = None
            self._set_pending_query_slot(service_hint or None)
            return AgentResult(
                True,
                "Which song or artist?",
                {
                    "needs_song_clarification": True,
                    "service": service_hint or None,
                    "_non_retryable": True,
                },
            )

        if service_hint in self._allowlist.search_templates and query:
            self._pending_play = None
            return self._handle_service_launch(service_hint, query, mode="play")

        if query and query.lower() not in _GENERIC_BARE_PLAY_QUERIES:
            services = self._available_services()
            prompt = self._format_service_prompt(services)
            self._pending_play = (query, services)
            labels = tuple(self._label_for_service(s) for s in services)
            return AgentResult(
                True,
                prompt,
                {
                    "needs_service_clarification": True,
                    "query": query,
                    "choices": labels,
                    "_non_retryable": True,
                },
            )

        try:
            self._actions.send_key_fn(VK_MEDIA_PLAY_PAUSE)
        except Exception as exc:
            return AgentResult(False, f"Could not send play/resume media key: {exc}")

        self._playback_state = "playing"
        self._emit_terminal("play_resume", "system_media")

        def _undo_play() -> AgentResult:
            self._actions.send_key_fn(VK_MEDIA_PLAY_PAUSE)
            self._playback_state = "paused"
            return AgentResult(True, "Paused playback.")

        norm = (context.normalized_transcript or "").lower()
        msg = "Resumed playback." if "resume" in norm else "Started playback."
        return AgentResult(
            True,
            msg,
            {"action": "play", "vk_code": VK_MEDIA_PLAY_PAUSE, "_non_retryable": True},
            undo_fn=_undo_play,
        )

    def _handle_pause(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        norm = (context.normalized_transcript or context.raw_transcript or "").lower()
        action_word = str(params.get("action", "")).strip().lower()
        is_stop = action_word == "stop" or norm.startswith("stop")
        vk = VK_MEDIA_STOP if is_stop else VK_MEDIA_PLAY_PAUSE

        try:
            self._actions.send_key_fn(vk)
        except Exception as exc:
            return AgentResult(False, f"Could not send media stop/pause key: {exc}")

        self._playback_state = "stopped" if is_stop else "paused"
        self._emit_terminal("stop" if is_stop else "pause", "system_media")

        def _undo_pause() -> AgentResult:
            self._actions.send_key_fn(VK_MEDIA_PLAY_PAUSE)
            self._playback_state = "playing"
            return AgentResult(True, "Resumed playback.")

        return AgentResult(
            True,
            "Stopped media playback." if is_stop else "Paused playback.",
            {"action": self._playback_state, "vk_code": vk, "_non_retryable": True},
            undo_fn=_undo_pause,
        )

    def _handle_track_step(self, direction: str) -> AgentResult:
        vk = VK_MEDIA_NEXT_TRACK if direction == "next" else VK_MEDIA_PREV_TRACK
        try:
            self._actions.send_key_fn(vk)
        except Exception as exc:
            return AgentResult(False, f"Could not skip to {direction} track: {exc}")

        self._emit_terminal(f"{direction}_track", "system_media")

        def _undo_track() -> AgentResult:
            reverse_vk = VK_MEDIA_PREV_TRACK if direction == "next" else VK_MEDIA_NEXT_TRACK
            self._actions.send_key_fn(reverse_vk)
            return AgentResult(
                True,
                "Went back to the previous track." if direction == "next" else "Skipped forward again.",
            )

        msg = (
            "Skipped to the next track."
            if direction == "next"
            else "Went back to the previous track."
        )
        return AgentResult(
            True,
            msg,
            {"action": f"{direction}_track", "vk_code": vk, "_non_retryable": True},
            undo_fn=_undo_track,
        )

    def _read_mute_state(self) -> bool | None:
        if self._actions.get_mute_fn is not None:
            return self._actions.get_mute_fn()
        if self._actions.set_mute_fn is _default_set_mute:
            return _default_get_mute()
        return None

    def _handle_media_volume(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        action = str(params.get("action", "")).lower()
        direction = str(params.get("direction", "")).lower()
        level_raw = params.get("level")
        norm = (context.normalized_transcript or "").lower()

        try:
            if action == "mute" or norm == "mute media":
                prev_muted = self._read_mute_state()
                self._actions.set_mute_fn(True)
                self._emit_terminal("mute", "system_volume")

                def _undo_mute(prev: bool | None = prev_muted) -> AgentResult:
                    target = False if prev is None else prev
                    self._actions.set_mute_fn(target)
                    return AgentResult(True, "Unmuted media audio." if not target else "Restored mute state.")

                return AgentResult(
                    True,
                    "Muted media volume.",
                    {"muted": True, "_non_retryable": True},
                    undo_fn=_undo_mute,
                )

            if action == "unmute" or norm == "unmute media":
                prev_muted = self._read_mute_state()
                self._actions.set_mute_fn(False)
                self._emit_terminal("unmute", "system_volume")

                def _undo_unmute(prev: bool | None = prev_muted) -> AgentResult:
                    target = True if prev is None else prev
                    self._actions.set_mute_fn(target)
                    return AgentResult(True, "Muted media audio." if target else "Restored unmute state.")

                return AgentResult(
                    True,
                    "Unmuted media volume.",
                    {"muted": False, "_non_retryable": True},
                    undo_fn=_undo_unmute,
                )

            step = int(level_raw) if level_raw is not None else self._config.default_volume_step
            prev_volume = self._actions.get_volume_fn()
            if direction == "up" or action in {"increase", "raise"} or "up" in norm:
                new_level = self._actions.set_volume_fn(prev_volume + step)
            elif direction == "down" or action in {"lower", "decrease"} or "down" in norm:
                new_level = self._actions.set_volume_fn(prev_volume - step)
            elif level_raw is not None:
                new_level = self._actions.set_volume_fn(int(level_raw))
            else:
                return AgentResult(False, "Please specify media volume up, down, or mute.")

            def _verify_vol(_res: AgentResult, expected: int = new_level) -> tuple[bool, str]:
                actual = self._actions.get_volume_fn()
                if abs(actual - expected) > 2:
                    return False, f"volume remained at {actual}%"
                return True, "ok"

            def _undo_vol(previous: int = prev_volume) -> AgentResult:
                restored = self._actions.set_volume_fn(previous)
                return AgentResult(True, f"Restored media volume to {restored} percent.")

            self._emit_terminal("volume", f"system_volume:{new_level}%")
            return AgentResult(
                True,
                f"Media volume set to {new_level} percent.",
                {"volume": new_level, "previous_volume": prev_volume},
                verify_fn=_verify_vol,
                undo_fn=_undo_vol,
            )
        except Exception as exc:
            return AgentResult(False, f"Could not adjust media volume: {exc}")

    def _handle_service_launch(
        self,
        service: str,
        query: str,
        *,
        mode: str,
    ) -> AgentResult:
        label = _SERVICE_LABELS.get(service, service)
        safe_query = sanitize_untrusted_text(query, max_len=160)

        if mode == "play" and self._is_vague_query(safe_query):
            self._pending_play = None
            self._set_pending_query_slot(service)
            return AgentResult(
                True,
                "Which song or artist?",
                {
                    "needs_song_clarification": True,
                    "service": service,
                    "_non_retryable": True,
                },
            )

        if mode == "play" and service in {"youtube", "youtube_music"}:
            resolved: ResolveResult | None = self._resolver.resolve(service, safe_query)
            if resolved is not None and resolved.candidates:
                return self._open_candidate_watch(
                    service=service,
                    query=safe_query,
                    candidates=resolved.candidates,
                    index=resolved.selected_index,
                    provider=resolved.provider,
                    cached=resolved.cached,
                    stale=resolved.stale,
                )

            try:
                search_url = build_allowlisted_search_url(service, safe_query, self._allowlist)
                self._actions.open_target_fn(search_url)
            except (ValueError, PermissionError) as exc:
                return AgentResult(False, str(exc), {"_non_retryable": True})
            except Exception as exc:
                return AgentResult(
                    False,
                    f"Could not open {label}: {exc}",
                    {"service": service, "_non_retryable": True},
                )

            self._emit_terminal(f"search_fallback_{service}", label, search_url)
            logger.info("Media fallback search opened: service=%s candidates=0", service)
            has_verifier = (
                self._actions.verify_window_fn is not None
                or self._uses_default_launcher
            )
            verify_cb = (
                (lambda _res, svc=service: self._check_window(svc))
                if has_verifier
                else None
            )
            return AgentResult(
                True,
                "I couldn't pick a video, so I opened the search results.",
                {
                    "service": service,
                    "target": label,
                    "query": safe_query,
                    "url": search_url,
                    "fallback_search": True,
                    "_non_retryable": True,
                },
                verify_fn=verify_cb,
            )

        try:
            url = build_allowlisted_search_url(service, safe_query, self._allowlist)
        except (ValueError, PermissionError) as exc:
            return AgentResult(False, str(exc), {"_non_retryable": True})

        try:
            self._actions.open_target_fn(url)
        except Exception as exc:
            return AgentResult(
                False,
                f"Could not open {label}: {exc}",
                {"service": service, "query": safe_query, "_non_retryable": True},
            )

        self._emit_terminal(f"{mode}_{service}", label, url)
        has_verifier = (
            self._actions.verify_window_fn is not None
            or self._uses_default_launcher
        )
        verify_cb = (
            (lambda _res, svc=service: self._check_window(svc))
            if has_verifier
            else None
        )

        if service == "spotify":
            spoken = f"I opened Spotify search for {safe_query}. I can't start a specific song."
        else:
            spoken = f"Opened {label} search results for {safe_query}."

        return AgentResult(
            True,
            spoken,
            {
                "service": service,
                "target": label,
                "query": safe_query,
                "url": url,
                "_non_retryable": True,
            },
            verify_fn=verify_cb,
        )

    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        """Execute allowlisted media playback controls, watch URL launch, or search."""
        intent = context.intent or str(params.get("_intent", ""))
        if intent == "media_play":
            return self._handle_play(params, context)
        if intent == "media_pause":
            return self._handle_pause(params, context)
        if intent == "media_next":
            return self._handle_track_step("next")
        if intent == "media_previous":
            return self._handle_track_step("previous")
        if intent == "media_volume":
            return self._handle_media_volume(params, context)
        if intent == "media_play_result_choice":
            return self._handle_result_choice(params, context)
        if intent == "media_close":
            return self._handle_close(params, context)
        if intent == "media_play_youtube_music":
            return self._handle_service_launch(
                "youtube_music", str(params.get("query", "")), mode="play"
            )
        if intent == "media_search_youtube_music":
            return self._handle_service_launch(
                "youtube_music", str(params.get("query", "")), mode="search"
            )
        if intent == "media_play_youtube":
            return self._handle_service_launch(
                "youtube", str(params.get("query", "")), mode="play"
            )
        if intent == "media_search_youtube":
            return self._handle_service_launch(
                "youtube", str(params.get("query", "")), mode="search"
            )
        if intent == "media_play_spotify":
            return self._handle_service_launch(
                "spotify", str(params.get("query", "")), mode="play"
            )
        if intent == "media_search_spotify":
            return self._handle_service_launch(
                "spotify", str(params.get("query", "")), mode="search"
            )
        return AgentResult(False, f"Unsupported media intent: {intent}", {"_non_retryable": True})
