"""System agent: allowlisted app control, volume, brightness, lock, screenshot, status, and file search."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable
import webbrowser

import jellyfish
from rapidfuzz import fuzz
import yaml

from core.config import SystemAgentConfig
from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel

logger = logging.getLogger(__name__)
_UNRESOLVED_APP_SLOTS = frozenset(
    {"", "it", "that", "this", "one", "app", "that app", "this app", "the app", "an app"}
)


@dataclass(frozen=True)
class AllowlistedApp:
    """Static or discovered desktop app / shortcut / UWP entry."""

    key: str
    aliases: tuple[str, ...]
    command: tuple[str, ...] = ()
    uri: str | None = None
    process_name: str | None = None
    shortcut_path: Path | None = None
    app_id: str | None = None
    source: str = "config"


@dataclass(frozen=True)
class AppDiscoveryConfig:
    """Windows app discovery roots and blocklist rules."""

    enabled: bool = False
    scan_desktop: bool = True
    scan_start_menu: bool = True
    scan_apps_folder: bool = True
    blocked_names: tuple[str, ...] = ()
    blocked_keywords: tuple[str, ...] = ()
    blocked_appid_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileSearchConfig:
    """Allowlisted folders and limits for local file search."""

    directories: tuple[Path, ...]
    max_results: int = 10
    max_depth: int = 4


@dataclass(frozen=True)
class SystemAllowlist:
    """Loaded and validated allowlist configuration for SystemAgent."""

    apps: dict[str, AllowlistedApp]
    file_search: FileSearchConfig
    screenshots_dir: Path
    discovery: AppDiscoveryConfig = field(default_factory=AppDiscoveryConfig)
    blocked_labels: frozenset[str] = frozenset()


def _resolve_relative(base_dir: Path, raw_path: str) -> Path:
    expanded = Path(raw_path).expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    return (base_dir / expanded).resolve()


def _collapse_name(text: str) -> str:
    """Normalize app phrase by lowercasing and stripping non-alphanumerics."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _clean_app_aliases(name: str) -> tuple[str, ...]:
    cleaned = re.sub(r"\s+", " ", name.strip().lower())
    aliases = [cleaned] if cleaned else []
    without_parens = re.sub(r"\s*\([^)]*\)\s*", " ", cleaned)
    without_parens = re.sub(r"\s+", " ", without_parens).strip()
    if without_parens and without_parens not in aliases:
        aliases.append(without_parens)
    return tuple(aliases)


def _is_blocked_entry(
    display_name: str,
    app_id: str | None,
    discovery: AppDiscoveryConfig,
) -> bool:
    name_lower = display_name.strip().lower()
    if not name_lower:
        return True
    if name_lower in discovery.blocked_names:
        return True
    for kw in discovery.blocked_keywords:
        if kw and kw in name_lower:
            return True
    if app_id:
        app_id_lower = app_id.lower()
        for prefix in discovery.blocked_appid_prefixes:
            if prefix and app_id_lower.startswith(prefix.lower()):
                return True
    return False


def _scan_shortcut_dirs(
    roots: tuple[Path, ...], extensions: frozenset[str], recursive: bool
) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()
    for root in roots:
        try:
            if not root.is_dir():
                continue
            iterator = root.rglob("*") if recursive else root.iterdir()
            for item in iterator:
                if not item.is_file():
                    continue
                if item.suffix.lower() not in extensions:
                    continue
                resolved = item.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                found.append((item.stem.strip(), resolved))
        except OSError:
            continue
    return found


def _scan_apps_folder() -> list[tuple[str, str]]:
    """Query Windows shell:AppsFolder via COM (zero subprocess)."""
    try:
        import win32com.client

        shell = win32com.client.Dispatch("Shell.Application")
        folder = shell.NameSpace("shell:AppsFolder")
        if folder is None:
            return []
        return [
            (str(item.Name).strip(), str(item.Path).strip())
            for item in folder.Items()
            if getattr(item, "Name", None) and getattr(item, "Path", None)
        ]
    except Exception:
        return []


def discover_windows_apps(
    discovery: AppDiscoveryConfig,
    existing_apps: dict[str, AllowlistedApp],
) -> tuple[dict[str, AllowlistedApp], frozenset[str]]:
    """Merge Desktop shortcuts, Start Menu shortcuts, and StartApps minus blocklist."""
    apps = dict(existing_apps)
    blocked_labels: set[str] = set(discovery.blocked_names)

    def _register(
        display_name: str,
        *,
        source: str,
        shortcut_path: Path | None = None,
        app_id: str | None = None,
    ) -> None:
        if _is_blocked_entry(display_name, app_id, discovery):
            blocked_labels.add(display_name.strip().lower())
            return
        key = re.sub(r"\s+", " ", display_name.strip().lower())
        if not key or key in apps:
            return
        apps[key] = AllowlistedApp(
            key=key,
            aliases=_clean_app_aliases(display_name) or (key,),
            shortcut_path=shortcut_path,
            app_id=app_id,
            source=source,
        )

    if discovery.scan_desktop:
        desktop_roots = tuple(
            p
            for p in (
                Path.home() / "Desktop",
                Path(os.environ.get("PUBLIC", "")) / "Desktop"
                if os.environ.get("PUBLIC")
                else None,
            )
            if p is not None
        )
        for name, path in _scan_shortcut_dirs(
            desktop_roots, frozenset({".lnk", ".url", ".exe"}), recursive=False
        ):
            _register(name, source="desktop", shortcut_path=path)

    if discovery.scan_start_menu:
        appdata = os.environ.get("APPDATA")
        programdata = os.environ.get("ProgramData")
        sm_roots = tuple(
            p
            for p in (
                Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                if appdata
                else None,
                Path(programdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                if programdata
                else None,
            )
            if p is not None
        )
        for name, path in _scan_shortcut_dirs(
            sm_roots, frozenset({".lnk", ".url"}), recursive=True
        ):
            _register(name, source="start_menu", shortcut_path=path)

    if discovery.scan_apps_folder:
        for name, app_id in _scan_apps_folder():
            _register(name, source="apps_folder", app_id=app_id)

    return apps, frozenset(blocked_labels)


def load_allowlist(
    path: Path,
    project_root: Path | None = None,
    *,
    run_discovery: bool = True,
) -> SystemAllowlist:
    """Load strict SystemAgent allowlist rules and optional local app discovery."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Allowlist file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Root of allowlist.yaml must be a mapping.")

    root = project_root if project_root is not None else resolved.parent.parent

    apps: dict[str, AllowlistedApp] = {}
    apps_raw = raw.get("apps") or {}
    if not isinstance(apps_raw, dict):
        raise ValueError("'apps' in allowlist.yaml must be a mapping.")

    for key, spec in apps_raw.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid app entry for '{key}' in allowlist.yaml.")
        key_clean = str(key).strip().lower()
        aliases_raw = spec.get("aliases") or [key_clean]
        aliases = tuple(
            str(a).strip().lower() for a in aliases_raw if str(a).strip()
        )
        command_raw = spec.get("command") or []
        command = tuple(str(part) for part in command_raw if str(part).strip())
        uri = str(spec["uri"]).strip() if spec.get("uri") else None
        process_name = (
            str(spec["process_name"]).strip() if spec.get("process_name") else None
        )
        app_id = str(spec["app_id"]).strip() if spec.get("app_id") else None
        if not command and not uri and not app_id:
            raise ValueError(
                f"Allowlisted app '{key}' must define 'command', 'uri', or 'app_id'."
            )
        apps[key_clean] = AllowlistedApp(
            key=key_clean,
            aliases=aliases or (key_clean,),
            command=command,
            uri=uri,
            process_name=process_name,
            app_id=app_id,
            source="config",
        )

    disc_raw = raw.get("discovery") or {}
    if not isinstance(disc_raw, dict):
        raise ValueError("'discovery' in allowlist.yaml must be a mapping.")
    discovery = AppDiscoveryConfig(
        enabled=bool(disc_raw.get("enabled", False)),
        scan_desktop=bool(disc_raw.get("scan_desktop", True)),
        scan_start_menu=bool(disc_raw.get("scan_start_menu", True)),
        scan_apps_folder=bool(disc_raw.get("scan_apps_folder", True)),
        blocked_names=tuple(
            str(x).strip().lower()
            for x in disc_raw.get("blocked_names") or ()
            if str(x).strip()
        ),
        blocked_keywords=tuple(
            str(x).strip().lower()
            for x in disc_raw.get("blocked_keywords") or ()
            if str(x).strip()
        ),
        blocked_appid_prefixes=tuple(
            str(x).strip()
            for x in disc_raw.get("blocked_appid_prefixes") or ()
            if str(x).strip()
        ),
    )

    blocked_labels: frozenset[str] = frozenset(discovery.blocked_names)
    if run_discovery and discovery.enabled:
        apps, blocked_labels = discover_windows_apps(discovery, apps)

    fs_raw = raw.get("file_search") or {}
    if not isinstance(fs_raw, dict):
        raise ValueError("'file_search' in allowlist.yaml must be a mapping.")
    dirs_raw = fs_raw.get("directories") or ["~/Desktop", "~/Documents", "~/Downloads"]
    directories = tuple(_resolve_relative(root, str(d)) for d in dirs_raw)
    max_results = max(1, int(fs_raw.get("max_results", 10)))
    max_depth = max(1, int(fs_raw.get("max_depth", 4)))

    screenshots_raw = str(raw.get("screenshots_dir", "data/screenshots"))
    screenshots_dir = _resolve_relative(root, screenshots_raw)

    return SystemAllowlist(
        apps=apps,
        file_search=FileSearchConfig(
            directories=directories,
            max_results=max_results,
            max_depth=max_depth,
        ),
        screenshots_dir=screenshots_dir,
        discovery=discovery,
        blocked_labels=blocked_labels,
    )


_LAUNCHED_PROCS: list[subprocess.Popen[Any]] = []


def _spawn_detached(command: list[str]) -> None:
    """Spawn a GUI command detached without leaking open handles or ResourceWarnings."""
    _LAUNCHED_PROCS[:] = [proc for proc in _LAUNCHED_PROCS if proc.poll() is None]
    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    proc = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        close_fds=True,
        creationflags=creationflags,
    )
    _LAUNCHED_PROCS.append(proc)


def _default_open_app(app: AllowlistedApp) -> str:
    if app.shortcut_path is not None:
        os.startfile(str(app.shortcut_path))  # type: ignore[attr-defined]
        return f"Opened {app.key}."
    if app.command:
        # Only static YAML command parts are ever passed; shell=False always.
        _spawn_detached(list(app.command))
        return f"Opened {app.key}."
    if app.app_id:
        _spawn_detached(["explorer.exe", f"shell:AppsFolder\\{app.app_id}"])
        return f"Opened {app.key}."
    if app.uri:
        webbrowser.open(app.uri)
        return f"Opened {app.key}."
    raise ValueError(f"No launch target configured for {app.key}.")


def _resolve_shortcut_process_name(shortcut_path: Path) -> str | None:
    if shortcut_path.suffix.lower() == ".exe":
        return shortcut_path.name
    if shortcut_path.suffix.lower() != ".lnk":
        return None
    try:
        import win32com.client

        target = str(
            win32com.client.Dispatch("WScript.Shell")
            .CreateShortcut(str(shortcut_path))
            .Targetpath
        ).strip()
        if not target:
            return None
        exe_name = Path(target).name
        # Avoid killing host browser processes when closing a PWA shortcut.
        if exe_name.lower() in {"chrome.exe", "chrome_proxy.exe", "msedge.exe"}:
            return None
        return exe_name
    except Exception:
        return None


_SHELL_IDE_HOSTS = frozenset(
    {
        "windowsterminal.exe",
        "powershell.exe",
        "pwsh.exe",
        "cmd.exe",
        "conhost.exe",
        "code.exe",
        "cursor.exe",
        "antigravity.exe",
        "pycharm64.exe",
        "idea64.exe",
    }
)


def _window_matches_app(
    title: str,
    class_name: str,
    proc_name: str,
    app: AllowlistedApp,
    target_proc_lower: str | None,
) -> bool:
    """Return True when a visible top-level window belongs to the allowlisted app."""
    proc_lower = proc_name.lower()
    if app.key == "explorer":
        return class_name == "CabinetWClass"

    if target_proc_lower and proc_lower == target_proc_lower:
        return True

    title_lower = title.strip().lower()
    if not title_lower:
        return False

    # Do not accidentally close an IDE/terminal whose title mentions an app/file name.
    app_is_host = any(
        tok in app.key for tok in ("code", "cursor", "antigravity", "pycharm", "intellij", "terminal", "powershell", "cmd")
    )
    if proc_lower in _SHELL_IDE_HOSTS and not app_is_host:
        return False

    if app.key == "youtube" and "youtube music" in title_lower:
        return False

    aliases = (app.key, *app.aliases)
    for alias in aliases:
        clean_alias = alias.strip().lower()
        if not clean_alias:
            continue
        if title_lower == clean_alias:
            return True
        if re.search(rf"(?<![a-z0-9]){re.escape(clean_alias)}(?![a-z0-9])", title_lower):
            return True
    return False


def _close_matching_windows(app: AllowlistedApp, target_proc_lower: str | None) -> int:
    """Gracefully close visible top-level windows matching the app via WM_CLOSE."""
    try:
        import psutil
        import win32con
        import win32gui
        import win32process
    except ImportError:
        return 0

    closed = 0

    def _visit(hwnd: int, _extra: Any) -> bool:
        nonlocal closed
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title and app.key != "explorer":
                return True
            class_name = win32gui.GetClassName(hwnd)
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = ""
            if pid:
                try:
                    proc_name = psutil.Process(pid).name() or ""
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    proc_name = ""
            if _window_matches_app(title, class_name, proc_name, app, target_proc_lower):
                win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                closed += 1
        except Exception:
            return True
        return True

    try:
        win32gui.EnumWindows(_visit, None)
    except Exception:
        return closed
    return closed


def _default_close_app(app: AllowlistedApp) -> int:
    import psutil

    target_name = app.process_name
    if not target_name and app.command:
        target_name = Path(app.command[0]).name
    if not target_name and app.shortcut_path is not None:
        target_name = _resolve_shortcut_process_name(app.shortcut_path)

    target_lower = target_name.lower() if target_name else None
    if target_lower == "explorer.exe":
        target_lower = None

    # Prefer graceful window close first (handles UWP, PWA shortcuts like YouTube, and Explorer).
    closed_windows = _close_matching_windows(app, target_lower)
    if closed_windows > 0:
        return closed_windows

    candidate_procs: set[str] = set()
    if target_lower:
        candidate_procs.add(target_lower)
    elif app.app_id and "!" in app.app_id:
        uwp_exe = app.app_id.split("!")[-1].strip().lower()
        if uwp_exe and uwp_exe != "app":
            candidate_procs.add(f"{uwp_exe}.exe")
            collapsed = _collapse_name(app.key)
            if collapsed:
                candidate_procs.add(f"{collapsed}.exe")

    if not candidate_procs:
        return 0

    terminated = 0
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in candidate_procs:
                proc.terminate()
                terminated += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return terminated


def _with_volume_endpoint(action: Callable[[Any], Any]) -> Any:
    import comtypes
    from ctypes import POINTER, cast
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    comtypes.CoInitialize()
    try:
        speakers = AudioUtilities.GetSpeakers()
        if hasattr(speakers, "EndpointVolume"):
            endpoint = speakers.EndpointVolume
        else:
            interface = speakers.Activate(
                IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None
            )
            endpoint = cast(interface, POINTER(IAudioEndpointVolume))
        return action(endpoint)
    finally:
        comtypes.CoUninitialize()


def _default_get_volume() -> int:
    return int(
        _with_volume_endpoint(
            lambda ep: round(float(ep.GetMasterVolumeLevelScalar()) * 100)
        )
    )


def _default_set_volume(percent: int) -> int:
    clamped = max(0, min(100, int(percent)))
    _with_volume_endpoint(lambda ep: ep.SetMasterVolumeLevelScalar(clamped / 100.0, None))
    return clamped


def _default_set_mute(muted: bool) -> bool:
    _with_volume_endpoint(lambda ep: ep.SetMute(int(bool(muted)), None))
    return bool(muted)


def _default_get_mute() -> bool:
    return bool(_with_volume_endpoint(lambda ep: ep.GetMute()))


def _default_get_brightness() -> int:
    import screen_brightness_control as sbc

    current = sbc.get_brightness()
    if isinstance(current, list):
        if not current:
            raise RuntimeError("No controllable display reported brightness.")
        return int(current[0])
    return int(current)


def _default_set_brightness(percent: int) -> int:
    import screen_brightness_control as sbc

    clamped = max(0, min(100, int(percent)))
    sbc.set_brightness(clamped)
    return clamped


def _default_lock_screen() -> bool:
    user32 = getattr(ctypes, "windll", None)
    if user32 is None:
        return False
    return bool(user32.user32.LockWorkStation())


def _default_take_screenshot(target_dir: Path) -> Path:
    from PIL import ImageGrab

    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = target_dir / f"screenshot_{stamp}.png"
    image = ImageGrab.grab()
    image.save(str(out_path))
    return out_path


def _default_get_status() -> dict[str, Any]:
    import psutil

    cpu = float(psutil.cpu_percent(interval=0.1))
    mem = float(psutil.virtual_memory().percent)
    battery = psutil.sensors_battery()
    return {
        "cpu_percent": cpu,
        "memory_percent": mem,
        "battery_percent": int(round(battery.percent)) if battery is not None else None,
        "power_plugged": bool(battery.power_plugged) if battery is not None else None,
    }


@dataclass
class SystemActions:
    """Injectable OS/hardware callbacks for SystemAgent."""

    open_app_fn: Callable[[AllowlistedApp], str] = _default_open_app
    close_app_fn: Callable[[AllowlistedApp], int] = _default_close_app
    get_volume_fn: Callable[[], int] = _default_get_volume
    set_volume_fn: Callable[[int], int] = _default_set_volume
    set_mute_fn: Callable[[bool], bool] = _default_set_mute
    get_brightness_fn: Callable[[], int] = _default_get_brightness
    set_brightness_fn: Callable[[int], int] = _default_set_brightness
    lock_screen_fn: Callable[[], bool] = _default_lock_screen
    screenshot_fn: Callable[[Path], Path] = _default_take_screenshot
    status_fn: Callable[[], dict[str, Any]] = _default_get_status
    now_fn: Callable[[], datetime] = datetime.now
    get_mute_fn: Callable[[], bool] | None = None
    is_app_running_fn: Callable[[AllowlistedApp], bool] | None = None


def _default_is_app_running(app: AllowlistedApp, expect_running: bool = True) -> bool:
    """Poll briefly on Windows to confirm an allowlisted app window or process state."""
    import psutil

    target_name = app.process_name
    if not target_name and app.command:
        target_name = Path(app.command[0]).name
    target_lower = target_name.lower() if target_name else None
    if target_lower == "explorer.exe":
        target_lower = None

    def _probe_once() -> bool:
        try:
            import win32gui
            import win32process

            found_win = False

            def _visit(hwnd: int, _extra: Any) -> bool:
                nonlocal found_win
                if found_win:
                    return False
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                title = win32gui.GetWindowText(hwnd)
                class_name = win32gui.GetClassName(hwnd)
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                proc_name = ""
                if pid:
                    try:
                        proc_name = psutil.Process(pid).name() or ""
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        proc_name = ""
                if _window_matches_app(title, class_name, proc_name, app, target_lower):
                    found_win = True
                    return False
                return True

            win32gui.EnumWindows(_visit, None)
            if found_win:
                return True
        except Exception:
            pass

        if target_lower:
            for proc in psutil.process_iter(["name"]):
                try:
                    if (proc.info.get("name") or "").lower() == target_lower:
                        return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        return False

    # Wait briefly for slow Electron/desktop apps (or UWP processes) to finish spawning/closing.
    attempts = 16 if expect_running else 3
    sleep_s = 0.2 if expect_running else 0.15
    for i in range(attempts):
        state = _probe_once()
        if state == expect_running:
            return state
        if i + 1 < attempts:
            time.sleep(sleep_s)
    return _probe_once()


_FRIENDLY_APP_NAMES: dict[str, str] = {
    "youtube": "YouTube",
    "youtube music": "YouTube Music",
    "pycharm": "PyCharm",
    "spotify": "Spotify",
    "vscode": "VS Code",
    "whatsapp": "WhatsApp",
}


class SystemAgent(Agent):
    """Handles allowlisted Windows desktop controls and local read/search queries."""

    name = "system"
    intents = (
        "system_time",
        "system_status",
        "system_open_app",
        "system_close_app",
        "system_volume",
        "system_brightness",
        "system_screenshot",
        "system_file_search",
        "security_lock",
    )

    def __init__(
        self,
        config: SystemAgentConfig,
        allowlist: SystemAllowlist | None = None,
        actions: SystemActions | None = None,
        risk_level: RiskLevel = "low",
    ) -> None:
        self.risk_level = risk_level
        self._config = config
        self._allowlist = (
            allowlist if allowlist is not None else load_allowlist(config.allowlist_path)
        )
        self._actions = actions if actions is not None else SystemActions()

    @property
    def allowlist(self) -> SystemAllowlist:
        """Read-only view of loaded allowlist configuration and discovered apps."""
        return self._allowlist

    def _is_blocked_query(self, raw_app: str) -> str | None:
        cleaned = raw_app.strip().lower()
        if not cleaned:
            return None
        disc = self._allowlist.discovery
        if _is_blocked_entry(cleaned, None, disc):
            return cleaned
        collapsed = _collapse_name(cleaned)
        for label in self._allowlist.blocked_labels:
            if label == cleaned or (collapsed and _collapse_name(label) == collapsed):
                return label
        return None

    def _sorted_alias_entries(self) -> list[tuple[str, AllowlistedApp, int]]:
        source_rank = {"config": 0, "desktop": 1, "start_menu": 2, "apps_folder": 3}
        entries: list[tuple[str, AllowlistedApp, int]] = []
        seen: set[tuple[str, str]] = set()
        for app in sorted(
            self._allowlist.apps.values(),
            key=lambda a: (source_rank.get(a.source, 9), len(a.key)),
        ):
            rank = source_rank.get(app.source, 9)
            for raw_alias in (app.key, *app.aliases):
                alias = re.sub(r"\s+", " ", raw_alias.strip().lower())
                if not alias or (alias, app.key) in seen:
                    continue
                seen.add((alias, app.key))
                entries.append((alias, app, rank))
        return entries

    @staticmethod
    def format_app_display_name(app: AllowlistedApp) -> str:
        """Return a readable capitalization for a resolved allowlisted application."""
        key_clean = re.sub(r"\s+", " ", app.key.strip().lower())
        if key_clean in _FRIENDLY_APP_NAMES:
            return _FRIENDLY_APP_NAMES[key_clean]
        for alias in (app.key, *app.aliases):
            clean_alias = alias.strip()
            if clean_alias.lower() == key_clean and any(ch.isupper() for ch in clean_alias):
                return clean_alias
        return key_clean.title()

    def resolve_exact_app(self, raw_app: str) -> AllowlistedApp | None:
        """Resolve an app only via exact key, exact alias, or collapsed exact name match."""
        cleaned = re.sub(r"\s+", " ", raw_app.strip().lower())
        if not cleaned or any(ch in cleaned for ch in "&|;$><`"):
            return None
        if self._is_blocked_query(cleaned) is not None:
            return None

        alias_entries = self._sorted_alias_entries()
        candidates = [cleaned]
        for article in ("the ", "my ", "a "):
            if cleaned.startswith(article) and len(cleaned) > len(article):
                candidates.append(cleaned[len(article) :].strip())
        for base in list(candidates):
            if base.endswith(" app") and len(base) > 4:
                candidates.append(base[:-4].strip())

        for cand in candidates:
            if cand in self._allowlist.apps:
                return self._allowlist.apps[cand]
            for alias, app, _ in alias_entries:
                if alias == cand:
                    return app

        for cand in candidates:
            collapsed_cand = _collapse_name(cand)
            if not collapsed_cand:
                continue
            for alias, app, _ in alias_entries:
                if _collapse_name(alias) == collapsed_cand:
                    return app
        return None

    def find_multiple_apps(self, raw_app: str) -> tuple[AllowlistedApp, ...]:
        """Detect two or more distinct allowlisted apps mentioned inside an open target."""
        cleaned = re.sub(r"\s+", " ", raw_app.strip().lower())
        if not cleaned or any(ch in cleaned for ch in "&|;$><`"):
            return ()
        if self._is_blocked_query(cleaned) is not None:
            return ()
        if self.resolve_exact_app(cleaned) is not None:
            return ()

        alias_entries = [
            entry for entry in self._sorted_alias_entries() if len(entry[0]) >= 2
        ]
        # Match longest aliases first so multi-word names ("youtube music") stay one app.
        candidate_spans: list[tuple[int, int, int, int, AllowlistedApp]] = []
        for alias, app, rank in alias_entries:
            pattern = re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])")
            for hit in pattern.finditer(cleaned):
                candidate_spans.append(
                    (hit.end() - hit.start(), rank, hit.start(), hit.end(), app)
                )

        candidate_spans.sort(key=lambda item: (-item[0], item[1], item[2]))
        chosen: list[tuple[int, AllowlistedApp]] = []
        occupied: list[tuple[int, int]] = []
        seen_keys: set[str] = set()
        for _length, _rank, start, end, app in candidate_spans:
            if any(not (end <= o_start or start >= o_end) for o_start, o_end in occupied):
                continue
            occupied.append((start, end))
            if app.key not in seen_keys:
                seen_keys.add(app.key)
                chosen.append((start, app))

        chosen.sort(key=lambda item: item[0])
        apps = tuple(app for _pos, app in chosen)
        return apps if len(apps) >= 2 else ()

    def match_longest_alias_prefix(self, raw_app: str) -> tuple[AllowlistedApp, str] | None:
        """Match '<known app alias> <garbled remainder>' using longest alias prefix."""
        stripped = re.sub(r"\s+", " ", raw_app.strip())
        if not stripped or any(ch in stripped for ch in "&|;$><`"):
            return None
        if self._is_blocked_query(stripped) is not None:
            return None
        if self.resolve_exact_app(stripped) is not None:
            return None
        if len(self.find_multiple_apps(stripped)) >= 2:
            return None

        work = stripped
        for article in ("the ", "my ", "a "):
            if work.lower().startswith(article) and len(work) > len(article):
                work = work[len(article) :].strip()
                break

        work_lower = work.lower()
        entries = sorted(
            [e for e in self._sorted_alias_entries() if len(e[0]) >= 2],
            key=lambda item: (-len(item[0]), item[2]),
        )
        for alias, app, _ in entries:
            if work_lower.startswith(alias) and len(work) > len(alias):
                next_char = work[len(alias)]
                if not next_char.isspace():
                    continue
                remainder = work[len(alias) :].strip(" ,.")
                if remainder and remainder.lower() != "app":
                    return app, remainder
        return None

    def _resolve_app(self, raw_app: str) -> AllowlistedApp | None:
        exact = self.resolve_exact_app(raw_app)
        if exact is not None:
            return exact

        cleaned = re.sub(r"\s+", " ", raw_app.strip().lower())
        if not cleaned or any(ch in cleaned for ch in "&|;$><`"):
            return None

        alias_entries = [(alias, app) for alias, app, _ in self._sorted_alias_entries()]
        candidate = cleaned
        for article in ("the ", "my ", "a "):
            if cleaned.startswith(article) and len(cleaned) > len(article):
                candidate = cleaned[len(article) :].strip()
                break

        query_metaphone = jellyfish.metaphone(candidate)
        best_score = 0.0
        best_app: AllowlistedApp | None = None
        for alias, app in alias_entries:
            score = max(
                float(fuzz.ratio(candidate, alias)),
                float(fuzz.token_sort_ratio(candidate, alias)),
            )
            if query_metaphone and jellyfish.metaphone(alias) == query_metaphone:
                score = min(100.0, score + 10.0)
            if score > best_score:
                best_score = score
                best_app = app
        if best_score >= 82.0:
            return best_app
        return None

    def _handle_time(self, params: dict[str, Any]) -> AgentResult:
        now = self._actions.now_fn()
        kind = str(params.get("kind", "")).lower()
        if kind == "date":
            formatted = now.strftime("%A, %B %d, %Y")
            return AgentResult(True, f"Today is {formatted}.", {"date": formatted})
        formatted = now.strftime("%I:%M %p").lstrip("0")
        return AgentResult(True, f"It is {formatted}.", {"time": formatted})

    def _handle_status(self, params: dict[str, Any]) -> AgentResult:
        metric = str(params.get("metric", "system")).lower()
        try:
            stats = self._actions.status_fn()
        except Exception as exc:
            return AgentResult(False, f"Could not read system status: {exc}")

        cpu = stats.get("cpu_percent")
        mem = stats.get("memory_percent")
        bat = stats.get("battery_percent")
        plugged = stats.get("power_plugged")

        if metric == "cpu":
            return AgentResult(True, f"CPU usage is {cpu:.0f} percent.", stats)
        if metric in {"memory", "ram"}:
            return AgentResult(True, f"Memory usage is {mem:.0f} percent.", stats)
        if metric == "battery":
            if bat is None:
                return AgentResult(True, "No battery detected on this system.", stats)
            state = "plugged in" if plugged else "on battery"
            return AgentResult(True, f"Battery is at {bat} percent, {state}.", stats)

        parts = [f"CPU is at {cpu:.0f} percent", f"memory at {mem:.0f} percent"]
        if bat is not None:
            state = "plugged in" if plugged else "on battery"
            parts.append(f"battery at {bat} percent ({state})")
        return AgentResult(True, ", ".join(parts) + ".", stats)

    def _check_app_running(self, app: AllowlistedApp, expect_running: bool) -> tuple[bool, str]:
        if self._actions.is_app_running_fn is not None:
            running = self._actions.is_app_running_fn(app)
        elif self._actions.open_app_fn is _default_open_app:
            running = _default_is_app_running(app, expect_running=expect_running)
        else:
            return True, "unverified_mock"

        if expect_running and not running:
            return False, f"{app.key} window/process did not start"
        if not expect_running and running:
            return False, f"{app.key} still appears to be running"
        return True, "ok"

    def _handle_open_app(self, params: dict[str, Any]) -> AgentResult:
        raw_app = str(params.get("app", "")).strip()
        if raw_app.lower() in _UNRESOLVED_APP_SLOTS:
            logger.debug("Unresolved app slot or pronoun in system_open_app: %r", raw_app)
            return AgentResult(
                False,
                "Which app do you mean?",
                {"_audit_result": "unresolved_app_slot", "_non_retryable": True},
            )
        app = self._resolve_app(raw_app)
        has_verifier = (
            self._actions.is_app_running_fn is not None
            or self._actions.open_app_fn is _default_open_app
        )

        def _make_open_result(selected: AllowlistedApp, msg: str) -> AgentResult:
            verify_cb = (
                (lambda _res, a=selected: self._check_app_running(a, True))
                if has_verifier
                else None
            )

            def _undo(a: AllowlistedApp = selected) -> AgentResult:
                self._actions.close_app_fn(a)
                return AgentResult(True, f"Closed {a.key}.")

            return AgentResult(
                True,
                msg,
                {"app": selected.key, "_non_retryable": True},
                verify_fn=verify_cb,
                undo_fn=_undo,
            )

        if app is not None and app.source == "config":
            try:
                message = self._actions.open_app_fn(app)
            except Exception as exc:
                return AgentResult(False, f"Failed to open {app.key}: {exc}")
            return _make_open_result(app, message)

        blocked = self._is_blocked_query(raw_app)
        if blocked is not None:
            return AgentResult(
                False, f"Access to '{blocked}' is blocked by allowlist rules."
            )
        if app is None:
            logger.debug("Rejected system_open_app because %r is not on allowlist.", raw_app)
            return AgentResult(
                False,
                f"I couldn't find an app called {raw_app}.",
                {"_audit_result": "not_on_allowlist", "_non_retryable": True},
            )
        try:
            message = self._actions.open_app_fn(app)
        except Exception as exc:
            return AgentResult(False, f"Failed to open {app.key}: {exc}")
        return _make_open_result(app, message)

    def _handle_close_app(self, params: dict[str, Any]) -> AgentResult:
        raw_app = str(params.get("app", "")).strip()
        if raw_app.lower() in _UNRESOLVED_APP_SLOTS:
            logger.debug("Unresolved app slot or pronoun in system_close_app: %r", raw_app)
            return AgentResult(
                False,
                "Which app do you mean?",
                {"_audit_result": "unresolved_app_slot", "_non_retryable": True},
            )
        app = self._resolve_app(raw_app)
        if app is None or app.source != "config":
            blocked = self._is_blocked_query(raw_app)
            if blocked is not None:
                return AgentResult(
                    False, f"Access to '{blocked}' is blocked by allowlist rules."
                )
        if app is None:
            logger.debug("Rejected system_close_app because %r is not on allowlist.", raw_app)
            return AgentResult(
                False,
                f"I couldn't find an app called {raw_app}.",
                {"_audit_result": "not_on_allowlist", "_non_retryable": True},
            )
        try:
            count = self._actions.close_app_fn(app)
        except Exception as exc:
            return AgentResult(False, f"Failed to close {app.key}: {exc}")
        if count == 0:
            return AgentResult(True, f"{app.key} does not appear to be running.", {"app": app.key, "closed": 0})

        has_verifier = (
            self._actions.is_app_running_fn is not None
            or self._actions.close_app_fn is _default_close_app
        )
        verify_cb = (
            (lambda _res, a=app: self._check_app_running(a, False))
            if has_verifier
            else None
        )

        def _undo_reopen(a: AllowlistedApp = app) -> AgentResult:
            msg = self._actions.open_app_fn(a)
            return AgentResult(True, f"Reopened {a.key}: {msg}", {"app": a.key})

        return AgentResult(
            True,
            f"Closed {app.key}.",
            {"app": app.key, "closed": count},
            verify_fn=verify_cb,
            undo_fn=_undo_reopen,
        )

    def _read_mute_state(self) -> bool | None:
        if self._actions.get_mute_fn is not None:
            return self._actions.get_mute_fn()
        if self._actions.set_mute_fn is _default_set_mute:
            return _default_get_mute()
        return None

    def _handle_volume(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        action = str(params.get("action", "")).lower()
        direction = str(params.get("direction", "")).lower()
        level_raw = params.get("level")
        norm = context.normalized_transcript.lower()

        try:
            if action == "mute" or norm == "mute":
                prev_muted = self._read_mute_state()
                self._actions.set_mute_fn(True)

                def _verify_mute(_res: AgentResult) -> tuple[bool, str]:
                    cur = self._read_mute_state()
                    if cur is not None and not cur:
                        return False, "audio remained unmuted"
                    return True, "ok"

                def _undo_mute(prev: bool | None = prev_muted) -> AgentResult:
                    target = False if prev is None else prev
                    self._actions.set_mute_fn(target)
                    return AgentResult(True, "Unmuted volume." if not target else "Restored mute state.")

                return AgentResult(
                    True,
                    "Volume muted.",
                    {"muted": True},
                    verify_fn=_verify_mute if prev_muted is not None or self._actions.get_mute_fn is not None else None,
                    undo_fn=_undo_mute,
                )

            if action == "unmute" or norm == "unmute":
                prev_muted = self._read_mute_state()
                self._actions.set_mute_fn(False)

                def _verify_unmute(_res: AgentResult) -> tuple[bool, str]:
                    cur = self._read_mute_state()
                    if cur is not None and cur:
                        return False, "audio remained muted"
                    return True, "ok"

                def _undo_unmute(prev: bool | None = prev_muted) -> AgentResult:
                    target = True if prev is None else prev
                    self._actions.set_mute_fn(target)
                    return AgentResult(True, "Restored muted state." if target else "Restored unmute state.")

                return AgentResult(
                    True,
                    "Volume unmuted.",
                    {"muted": False},
                    verify_fn=_verify_unmute if prev_muted is not None or self._actions.get_mute_fn is not None else None,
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
                return AgentResult(False, "Please specify a volume level or direction.")

            def _verify_vol(_res: AgentResult, expected: int = new_level) -> tuple[bool, str]:
                actual = self._actions.get_volume_fn()
                if abs(actual - expected) > 1:
                    return False, f"expected volume {expected}%, read {actual}%"
                return True, "ok"

            def _undo_vol(prev: int = prev_volume) -> AgentResult:
                restored = self._actions.set_volume_fn(prev)
                return AgentResult(True, f"Restored volume to {restored} percent.", {"volume": restored})

            return AgentResult(
                True,
                f"Volume set to {new_level} percent.",
                {"volume": new_level},
                verify_fn=_verify_vol,
                undo_fn=_undo_vol,
            )
        except Exception as exc:
            return AgentResult(False, f"Could not adjust volume: {exc}")

    def _handle_brightness(self, params: dict[str, Any]) -> AgentResult:
        action = str(params.get("action", "")).lower()
        direction = str(params.get("direction", "")).lower()
        level_raw = params.get("level")

        try:
            step = int(level_raw) if level_raw is not None else self._config.default_brightness_step
            prev_brightness = self._actions.get_brightness_fn()
            if direction == "up" or action in {"increase", "raise"}:
                new_level = self._actions.set_brightness_fn(prev_brightness + step)
            elif direction == "down" or action in {"lower", "decrease", "dim"}:
                new_level = self._actions.set_brightness_fn(prev_brightness - step)
            elif level_raw is not None:
                new_level = self._actions.set_brightness_fn(int(level_raw))
            else:
                return AgentResult(False, "Please specify a brightness level or direction.")

            def _verify_bri(_res: AgentResult, expected: int = new_level) -> tuple[bool, str]:
                actual = self._actions.get_brightness_fn()
                if abs(actual - expected) > 2:
                    return False, f"expected brightness {expected}%, read {actual}%"
                return True, "ok"

            def _undo_bri(prev: int = prev_brightness) -> AgentResult:
                restored = self._actions.set_brightness_fn(prev)
                return AgentResult(True, f"Restored brightness to {restored} percent.", {"brightness": restored})

            return AgentResult(
                True,
                f"Brightness set to {new_level} percent.",
                {"brightness": new_level},
                verify_fn=_verify_bri,
                undo_fn=_undo_bri,
            )
        except Exception as exc:
            return AgentResult(False, f"Could not adjust brightness: {exc}")

    def _handle_lock(self) -> AgentResult:
        try:
            ok = self._actions.lock_screen_fn()
        except Exception as exc:
            return AgentResult(False, f"Could not lock workstation: {exc}")
        if not ok:
            return AgentResult(False, "Lock screen request did not succeed.")
        return AgentResult(True, "Locking your computer.")

    def _handle_screenshot(self) -> AgentResult:
        try:
            saved = self._actions.screenshot_fn(self._allowlist.screenshots_dir)
        except Exception as exc:
            return AgentResult(False, f"Failed to capture screenshot: {exc}")

        def _verify_shot(_res: AgentResult, p: Path = saved) -> tuple[bool, str]:
            if not p.is_file():
                return False, f"screenshot file {p.name} missing"
            return True, "ok"

        return AgentResult(
            True,
            f"Saved screenshot to {saved.name}.",
            {"path": str(saved)},
            verify_fn=_verify_shot,
        )

    def _handle_file_search(self, params: dict[str, Any]) -> AgentResult:
        query = str(params.get("query", "")).strip().lower()
        if not query:
            return AgentResult(False, "Please tell me what file name to search for.")

        tokens = [tok for tok in query.split() if tok]
        fs_cfg = self._allowlist.file_search
        matches: list[Path] = []

        for root in fs_cfg.directories:
            if not root.exists() or not root.is_dir():
                continue
            root_resolved = root.resolve()
            root_depth = len(root_resolved.parts)
            for current_dir, dirnames, filenames in os.walk(root_resolved):
                current_path = Path(current_dir)
                if len(current_path.parts) - root_depth >= fs_cfg.max_depth:
                    dirnames[:] = []
                for fname in filenames:
                    fname_lower = fname.lower()
                    if all(tok in fname_lower for tok in tokens):
                        candidate = (current_path / fname).resolve()
                        if not candidate.is_relative_to(root_resolved):
                            continue
                        matches.append(candidate)
                        if len(matches) >= fs_cfg.max_results:
                            break
                if len(matches) >= fs_cfg.max_results:
                    break
            if len(matches) >= fs_cfg.max_results:
                break

        if not matches:
            return AgentResult(
                True,
                f"No files matching '{query}' were found in your allowlisted folders.",
                {"matches": []},
            )

        summary_names = ", ".join(p.name for p in matches[:5])
        more = f" and {len(matches) - 5} more" if len(matches) > 5 else ""
        return AgentResult(
            True,
            f"Found {len(matches)} file(s): {summary_names}{more}.",
            {"matches": [str(p) for p in matches]},
        )

    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        """Dispatch the system intent to its pre-written handler."""
        intent = context.intent or str(params.get("_intent", ""))
        if intent == "system_time":
            return self._handle_time(params)
        if intent == "system_status":
            return self._handle_status(params)
        if intent == "system_open_app":
            return self._handle_open_app(params)
        if intent == "system_close_app":
            return self._handle_close_app(params)
        if intent == "system_volume":
            return self._handle_volume(params, context)
        if intent == "system_brightness":
            return self._handle_brightness(params)
        if intent == "security_lock":
            return self._handle_lock()
        if intent == "system_screenshot":
            return self._handle_screenshot()
        if intent == "system_file_search":
            return self._handle_file_search(params)
        return AgentResult(False, f"Unsupported system intent: {intent}")
