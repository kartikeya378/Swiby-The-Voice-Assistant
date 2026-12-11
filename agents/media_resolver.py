"""Video metadata resolution (yt-dlp default, swappable provider) with strict ID validation.

Security note:
    YtDlpProvider invokes yt-dlp in-process with ``ytsearch5:<query>`` rather than
    Swiby's SafeHttpClient. In live probing of yt-dlp==2026.12.6 with
    extract_flat=True and skip_download=True, only ``www.youtube.com`` is contacted.
    Raw URLs returned by search providers are NEVER stored or opened: only candidate
    video IDs matching ``^[A-Za-z0-9_-]{11}$`` are accepted, and watch URLs are built
    exclusively from fixed allowlisted templates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import re
import threading
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

from agents.web_client import sanitize_untrusted_text
from core.config import MediaAgentConfig
from kb.store import KnowledgeBase, WebCacheEntry

logger = logging.getLogger(__name__)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DEFAULT_WATCH_TEMPLATES: dict[str, str] = {
    "youtube": "https://www.youtube.com/watch?v={video_id}",
    "youtube_music": "https://music.youtube.com/watch?v={video_id}",
}


class ResolverError(Exception):
    """Base error raised cleanly when video metadata resolution fails."""


class ResolverTimeoutError(ResolverError, TimeoutError):
    """Raised when the worker thread exceeds the configured resolver hard timeout."""


class ResolverUnavailableError(ResolverError):
    """Raised when a resolver provider is disabled, unconfigured, or unreachable."""


@dataclass(frozen=True)
class VideoCandidate:
    """Validated and sanitized video candidate metadata (never stores external URLs)."""

    video_id: str
    title: str
    channel: str
    duration_s: int | None
    short_status: str = "unknown"  # "short" | "not_short" | "unknown"
    live_status: str = "unknown"   # "live" | "not_live" | "unknown"

    @property
    def metadata_unknown(self) -> bool:
        """Return True when duration or live metadata was missing and status is unknown."""
        return self.short_status == "unknown" or self.live_status == "unknown"

    def to_cache_dict(self) -> dict[str, Any]:
        """Serialize strictly sanitized metadata fields for KB web_cache storage."""
        return {
            "video_id": self.video_id,
            "title": self.title,
            "channel": self.channel,
            "duration_s": self.duration_s,
            "short_status": self.short_status,
            "live_status": self.live_status,
        }

    @classmethod
    def from_cache_dict(cls, raw: dict[str, Any]) -> VideoCandidate | None:
        """Rebuild and re-validate a cached candidate; drop corrupt or invalid IDs."""
        vid = str(raw.get("video_id", "")).strip()
        if not is_valid_video_id(vid):
            return None
        dur_raw = raw.get("duration_s")
        duration_s = int(dur_raw) if isinstance(dur_raw, int) and dur_raw >= 0 else None
        short_status = str(raw.get("short_status", "unknown"))
        if short_status not in {"short", "not_short", "unknown"}:
            short_status = "unknown"
        live_status = str(raw.get("live_status", "unknown"))
        if live_status not in {"live", "not_live", "unknown"}:
            live_status = "unknown"
        return cls(
            video_id=vid,
            title=sanitize_untrusted_text(raw.get("title"), 160) or "Untitled video",
            channel=sanitize_untrusted_text(raw.get("channel"), 120) or "Unknown channel",
            duration_s=duration_s,
            short_status=short_status,
            live_status=live_status,
        )


@dataclass(frozen=True)
class ResolveResult:
    """Resolved top candidates plus built watch URL and cache status."""

    service: str
    query: str
    candidates: tuple[VideoCandidate, ...]
    selected_index: int
    watch_url: str
    provider: str
    cached: bool = False
    stale: bool = False
    cache_age_seconds: float | None = None
    rejected_count: int = 0

    @property
    def selected(self) -> VideoCandidate:
        """Currently selected candidate."""
        return self.candidates[self.selected_index]


class VideoResolverProvider(Protocol):
    """Swappable search-metadata backend returning raw entry mappings."""

    name: str

    def search_raw(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 10.0,
    ) -> list[dict[str, Any]]:
        """Query up to max_results raw metadata dictionaries without downloading media."""


def is_valid_video_id(video_id: str) -> bool:
    """Validate strict YouTube 11-character video ID syntax."""
    return bool(_VIDEO_ID_RE.fullmatch(video_id.strip()))


def build_allowlisted_watch_url(
    service: str,
    video_id: str,
    *,
    allowed_hosts: frozenset[str],
    allowed_schemes: frozenset[str],
    watch_templates: dict[str, str] | None = None,
) -> str:
    """Construct an allowlisted YouTube/YouTube Music watch URL from a validated video ID."""
    clean_id = video_id.strip()
    if not is_valid_video_id(clean_id):
        raise ValueError(f"Rejected invalid YouTube video ID: {video_id!r}")

    clean_service = service.strip().lower()
    templates = watch_templates if watch_templates else _DEFAULT_WATCH_TEMPLATES
    template = templates.get(clean_service) or _DEFAULT_WATCH_TEMPLATES.get(clean_service)
    if not template:
        raise ValueError(f"No watch template configured for service '{service}'.")

    url = template.replace("{video_id}", clean_id)
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in allowed_schemes:
        raise PermissionError(f"URI scheme '{scheme}' is not allowlisted for watch URLs.")
    if host not in allowed_hosts:
        raise PermissionError(f"Host '{host}' is not allowlisted for watch URLs.")
    return url


def _invoke_with_hard_timeout(
    fn: Callable[[], list[dict[str, Any]]],
    *,
    timeout_s: float,
) -> list[dict[str, Any]]:
    """Run fn inside a daemon worker thread and return cleanly if timeout_s expires."""
    done = threading.Event()
    result_box: list[list[dict[str, Any]]] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=_worker, name="swiby-video-resolver", daemon=True)
    thread.start()
    if not done.wait(timeout=max(0.05, float(timeout_s))):
        raise ResolverTimeoutError(f"Video resolver timed out after {timeout_s:.1f}s.")
    if error_box:
        err = error_box[0]
        if isinstance(err, ResolverError):
            raise err
        raise ResolverUnavailableError(f"Video resolver error: {err}") from err
    return result_box[0] if result_box else []


class YtDlpProvider:
    """Default metadata-only video resolver using yt-dlp ytsearch5 with cookies/plugins off."""

    name = "yt_dlp"

    def search_raw(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 10.0,
    ) -> list[dict[str, Any]]:
        """Execute ytsearchN metadata extraction via yt_dlp.YoutubeDL with downloads disabled."""
        try:
            import yt_dlp
        except ImportError as exc:
            raise ResolverUnavailableError(
                "yt-dlp is not installed in the current environment."
            ) from exc

        opts: dict[str, Any] = {
            "skip_download": True,
            "extract_flat": True,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "ignoreconfig": True,
            "cookiefile": None,
            "cookiesfrombrowser": None,
            "plugin_dirs": [],
            "socket_timeout": float(timeout_s),
        }
        search_expr = f"ytsearch{max(1, int(max_results))}:{query}"
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(search_expr, download=False)
        if not isinstance(info, dict):
            return []
        entries = info.get("entries") or []
        return [dict(item) for item in entries if isinstance(item, dict)]


class YouTubeDataApiV3Provider:
    """Disabled-by-default stub for YouTube Data API v3 using an OS keyring API key."""

    name = "youtube_api"

    def __init__(self, config: MediaAgentConfig, keyring_backend: Any | None = None) -> None:
        self._config = config
        if keyring_backend is not None:
            self._keyring = keyring_backend
        else:
            import keyring

            self._keyring = keyring

    def search_raw(
        self,
        query: str,
        *,
        max_results: int = 5,
        timeout_s: float = 10.0,
    ) -> list[dict[str, Any]]:
        """Validate opt-in status and keyring API key before any Data API request."""
        _ = query, max_results, timeout_s
        if not self._config.youtube_api_enabled:
            raise ResolverUnavailableError(
                "YouTube Data API v3 provider is disabled in config/settings.yaml."
            )
        api_key = self._keyring.get_password(
            self._config.youtube_api_keyring_service,
            self._config.youtube_api_keyring_username,
        )
        if not api_key:
            raise ResolverUnavailableError(
                "No YouTube Data API v3 key found in OS keyring."
            )
        raise ResolverUnavailableError(
            "YouTube Data API v3 provider is a stub; keep media.resolver_provider set to 'yt_dlp'."
        )


def _normalize_candidate(entry: dict[str, Any]) -> VideoCandidate | None:
    """Validate candidate video ID, extract metadata status cleanly, and sanitize untrusted strings."""
    raw_id = str(entry.get("id", "")).strip()
    if not is_valid_video_id(raw_id):
        return None

    title = sanitize_untrusted_text(entry.get("title"), max_len=160) or "Untitled video"
    raw_channel = entry.get("channel") or entry.get("uploader") or entry.get("channel_id")
    channel = sanitize_untrusted_text(raw_channel, max_len=120) or "Unknown channel"

    raw_dur = entry.get("duration")
    duration_s: int | None = None
    if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool) and raw_dur >= 0:
        duration_s = int(round(float(raw_dur)))

    # Inspect provider URL only in-memory for Shorts classification; never store or open it.
    raw_hint_url = str(entry.get("url") or entry.get("webpage_url") or "").lower()
    raw_media_type = str(entry.get("media_type") or "").strip().lower()
    is_live_flag = entry.get("is_live")
    raw_live_status = str(entry.get("live_status") or "").strip().lower()

    if is_live_flag is True or raw_live_status in {"is_live", "is_upcoming"}:
        live_status = "live"
    elif is_live_flag is False or raw_live_status in {"not_live", "was_live", "post_live"}:
        live_status = "not_live"
    elif duration_s is not None and duration_s > 0:
        live_status = "not_live"
    else:
        live_status = "unknown"

    is_short_flag = entry.get("is_short")
    if is_short_flag is True or raw_media_type == "short" or "/shorts/" in raw_hint_url:
        short_status = "short"
    elif is_short_flag is False:
        short_status = "not_short"
    elif duration_s is None:
        short_status = "unknown"
    elif duration_s <= 60 and ("#short" in title.lower() or "#shorts" in title.lower()):
        short_status = "short"
    else:
        short_status = "not_short"

    return VideoCandidate(
        video_id=raw_id,
        title=title,
        channel=channel,
        duration_s=duration_s,
        short_status=short_status,
        live_status=live_status,
    )


class VideoResolver:
    """Resolves media queries into validated watch URLs with 30-minute KB caching."""

    def __init__(
        self,
        config: MediaAgentConfig,
        *,
        allowed_hosts: frozenset[str],
        allowed_schemes: frozenset[str] = frozenset({"https"}),
        watch_templates: dict[str, str] | None = None,
        kb: KnowledgeBase | None = None,
        provider: VideoResolverProvider | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = config
        self._allowed_hosts = allowed_hosts
        self._allowed_schemes = allowed_schemes
        self._watch_templates = dict(watch_templates or _DEFAULT_WATCH_TEMPLATES)
        self._kb = kb
        if provider is not None:
            self._provider = provider
        elif config.resolver_provider == "youtube_api":
            self._provider = YouTubeDataApiV3Provider(config)
        else:
            self._provider = YtDlpProvider()
        self._now = now_fn if now_fn is not None else (lambda: datetime.now(timezone.utc))

    @property
    def provider_name(self) -> str:
        """Identifier of the active resolver provider."""
        return getattr(self._provider, "name", "unknown")

    @staticmethod
    def _cache_key(query: str) -> str:
        norm = " ".join(query.strip().lower().split())
        return f"media_resolve:{norm}"

    def _filter_candidates(
        self,
        raw_entries: list[dict[str, Any]],
        *,
        allow_live: bool,
    ) -> tuple[list[VideoCandidate], int]:
        valid: list[VideoCandidate] = []
        rejected = 0
        for entry in raw_entries:
            cand = _normalize_candidate(entry)
            if cand is None:
                rejected += 1
                continue
            if cand.short_status == "short":
                continue
            if cand.live_status == "live" and not allow_live:
                continue
            valid.append(cand)
        return valid[: self._config.resolver_max_results], rejected

    def _load_cached_candidates(
        self,
        entry: WebCacheEntry | None,
        *,
        allow_live: bool,
    ) -> list[VideoCandidate]:
        if entry is None:
            return []
        raw_list = entry.payload.get("candidates") or []
        out: list[VideoCandidate] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            cand = VideoCandidate.from_cache_dict(item)
            if cand is None or cand.short_status == "short":
                continue
            if cand.live_status == "live" and not allow_live:
                continue
            out.append(cand)
        return out[: self._config.resolver_max_results]

    def resolve(self, service: str, query: str) -> ResolveResult | None:
        """Resolve query into validated top candidates + built watch URL, or None if unavailable."""
        clean_query = " ".join(query.strip().split())
        if not clean_query:
            return None

        allow_live = bool(re.search(r"\blive\b", clean_query, flags=re.IGNORECASE))
        now = self._now()
        cache_key = self._cache_key(clean_query)
        cached_entry: WebCacheEntry | None = (
            self._kb.get_web_cache(cache_key) if self._kb is not None else None
        )

        # 1. Serve fresh cached resolution (zero network calls).
        if cached_entry is not None and not cached_entry.is_expired(now=now):
            cached_cands = self._load_cached_candidates(cached_entry, allow_live=allow_live)
            if cached_cands:
                watch_url = build_allowlisted_watch_url(
                    service,
                    cached_cands[0].video_id,
                    allowed_hosts=self._allowed_hosts,
                    allowed_schemes=self._allowed_schemes,
                    watch_templates=self._watch_templates,
                )
                age_s = cached_entry.age_seconds(now=now)
                logger.info(
                    "Media resolver status=cache_hit provider=%s candidates=%d stale=False",
                    self.provider_name,
                    len(cached_cands),
                )
                return ResolveResult(
                    service=service,
                    query=clean_query,
                    candidates=tuple(cached_cands),
                    selected_index=0,
                    watch_url=watch_url,
                    provider=self.provider_name,
                    cached=True,
                    stale=False,
                    cache_age_seconds=age_s,
                )

        # 2. Query live provider in a worker thread with a hard timeout.
        rejected_count = 0
        try:
            raw_entries = _invoke_with_hard_timeout(
                lambda: self._provider.search_raw(
                    clean_query,
                    max_results=self._config.resolver_max_results,
                    timeout_s=self._config.resolver_timeout_seconds,
                ),
                timeout_s=self._config.resolver_timeout_seconds,
            )
            candidates, rejected_count = self._filter_candidates(raw_entries, allow_live=allow_live)
            if not candidates:
                logger.info(
                    "Media resolver status=empty provider=%s raw=%d valid=0 rejected_ids=%d",
                    self.provider_name,
                    len(raw_entries),
                    rejected_count,
                )
                return None

            if self._kb is not None:
                self._kb.set_web_cache(
                    cache_key=cache_key,
                    source_url="https://www.youtube.com/results",
                    payload={
                        "candidates": [c.to_cache_dict() for c in candidates],
                        "provider": self.provider_name,
                    },
                    ttl_seconds=self._config.resolver_cache_ttl_seconds,
                )

            watch_url = build_allowlisted_watch_url(
                service,
                candidates[0].video_id,
                allowed_hosts=self._allowed_hosts,
                allowed_schemes=self._allowed_schemes,
                watch_templates=self._watch_templates,
            )
            logger.info(
                "Media resolver status=ok provider=%s raw=%d valid=%d rejected_ids=%d cached=False",
                self.provider_name,
                len(raw_entries),
                len(candidates),
                rejected_count,
            )
            return ResolveResult(
                service=service,
                query=clean_query,
                candidates=tuple(candidates),
                selected_index=0,
                watch_url=watch_url,
                provider=self.provider_name,
                cached=False,
                stale=False,
                rejected_count=rejected_count,
            )
        except Exception as exc:
            # 3. On offline/timeout error, reuse expired cache entry if available.
            fallback_cands = self._load_cached_candidates(cached_entry, allow_live=allow_live)
            if cached_entry is not None and fallback_cands:
                watch_url = build_allowlisted_watch_url(
                    service,
                    fallback_cands[0].video_id,
                    allowed_hosts=self._allowed_hosts,
                    allowed_schemes=self._allowed_schemes,
                    watch_templates=self._watch_templates,
                )
                age_s = cached_entry.age_seconds(now=now)
                logger.info(
                    "Media resolver status=offline_cache_fallback provider=%s candidates=%d",
                    self.provider_name,
                    len(fallback_cands),
                )
                return ResolveResult(
                    service=service,
                    query=clean_query,
                    candidates=tuple(fallback_cands),
                    selected_index=0,
                    watch_url=watch_url,
                    provider=self.provider_name,
                    cached=True,
                    stale=True,
                    cache_age_seconds=age_s,
                )
            logger.info(
                "Media resolver status=failed provider=%s reason=%s candidates=0",
                self.provider_name,
                type(exc).__name__,
            )
            return None
