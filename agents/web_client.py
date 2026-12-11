"""Reusable domain-allowlisted HTTP client, KB cache coordinator, and output sanitizer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
from typing import Any, Callable
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

import requests
import yaml

from kb.store import KnowledgeBase, WebCacheEntry

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


class WebClientError(Exception):
    """Base error raised by the safe web client and cache coordinator."""


class BlockedDomainError(PermissionError):
    """Raised when a URL scheme, credentials, or domain is rejected by allowlist."""


class BlockedRedirectError(BlockedDomainError):
    """Raised when an HTTP redirect targets an unapproved domain or is malformed."""


class HttpTimeoutError(WebClientError, TimeoutError):
    """Raised when an allowlisted HTTP request times out."""


class HttpConnectionError(WebClientError, ConnectionError):
    """Raised when an allowlisted HTTP request fails to connect."""


class HttpStatusError(WebClientError):
    """Raised when an allowlisted HTTP server returns a 4xx/5xx error status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class InvalidResponseError(WebClientError, ValueError):
    """Raised when a server returns invalid JSON, malformed XML, or unusable payload."""


class OfflineUnavailableError(WebClientError):
    """Raised when offline and no usable cached response exists."""


class SearchRateLimitError(WebClientError):
    """Raised when the search provider rejects requests due to rate limiting."""


class SearchProviderError(WebClientError):
    """Raised when the search provider fails cleanly without retrying."""


def sanitize_untrusted_text(raw: Any, max_len: int = 500) -> str:
    """Strip ANSI escape sequences, control chars, HTML tags, and unsafe formatting."""
    text = str(raw or "")
    text = _ANSI_OSC_RE.sub(" ", text)
    text = _ANSI_CSI_RE.sub(" ", text)
    text = _ANSI_ESC_RE.sub(" ", text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = _CTRL_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", text).strip()
    if max_len > 3 and len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned[:max_len]


def format_age(seconds: float) -> str:
    """Format an elapsed cache age duration into human-readable units."""
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return "1 second" if secs == 1 else f"{secs} seconds"
    mins = secs // 60
    if mins < 60:
        return "1 minute" if mins == 1 else f"{mins} minutes"
    hours = mins // 60
    if hours < 48:
        return "1 hour" if hours == 1 else f"{hours} hours"
    days = hours // 24
    return "1 day" if days == 1 else f"{days} days"


def first_n_sentences(text: str, count: int = 2, max_chars: int = 240) -> str:
    """Return up to N sanitized sentences suitable for concise voice output."""
    cleaned = sanitize_untrusted_text(text, max_len=max(600, max_chars * 2))
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    short = " ".join(sentences[: max(1, count)]).strip()
    if len(short) > max_chars:
        return short[: max_chars - 3].rstrip() + "..."
    return short


def format_terminal_output(
    *,
    title: str,
    text: str,
    source_name: str,
    url: str,
    fetched_at: str = "",
    cached: bool = False,
    stale: bool = False,
    age_seconds: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Format sanitized web output consistently for terminal display."""
    safe_title = sanitize_untrusted_text(title, 180)
    safe_lines = [
        sanitize_untrusted_text(line, 2000)
        for line in str(text or "").splitlines()
        if line.strip()
    ]
    safe_text = "\n  ".join(safe_lines) if safe_lines else ""
    safe_source = sanitize_untrusted_text(source_name, 80)
    safe_url = sanitize_untrusted_text(url, 300)
    if cached:
        age_part = f", age={format_age(age_seconds)}" if age_seconds is not None else ""
        status = f"cached ({'expired/offline' if stale else 'fresh'}{age_part}, fetched={fetched_at or 'unknown'})"
    else:
        status = f"live (fetched={fetched_at or 'now'})"

    lines = [
        f"[{safe_source} | {safe_title}]",
        f"  {safe_text}",
        f"  Source: {safe_source} | URL: {safe_url} | Status: {status}",
    ]
    if metadata:
        parts = [
            f"{sanitize_untrusted_text(k, 40)}={sanitize_untrusted_text(v, 100)}"
            for k, v in metadata.items()
            if v is not None and str(v).strip()
        ]
        if parts:
            lines.append("  Metadata: " + ", ".join(parts))
    return "\n".join(lines)


@dataclass(frozen=True)
class RssFeedConfig:
    """Single configured RSS news feed entry."""

    name: str
    url: str
    publisher: str = ""


@dataclass(frozen=True)
class WebAllowlist:
    """Domain allowlist and configured RSS feeds loaded from config/allowlist.yaml."""

    allowed_domains: frozenset[str]
    rss_feeds: tuple[RssFeedConfig, ...]


def load_web_allowlist(path: Path) -> WebAllowlist:
    """Load allowed web domains and RSS feed URLs from allowlist.yaml."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Allowlist file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Root of allowlist.yaml must be a mapping.")

    web_raw = raw.get("web") or {}
    if not isinstance(web_raw, dict):
        raise ValueError("'web' in allowlist.yaml must be a mapping.")

    domains = frozenset(
        str(d).strip().lower()
        for d in web_raw.get("allowed_domains") or ()
        if str(d).strip()
    )
    feeds: list[RssFeedConfig] = []
    for item in web_raw.get("rss_feeds") or ():
        if isinstance(item, dict) and item.get("url"):
            feeds.append(
                RssFeedConfig(
                    name=str(item.get("name", "News")).strip(),
                    url=str(item["url"]).strip(),
                    publisher=str(item.get("publisher", "")).strip(),
                )
            )
    return WebAllowlist(allowed_domains=domains, rss_feeds=tuple(feeds))


def load_rss_feeds(path: Path | None) -> tuple[RssFeedConfig, ...]:
    """Load RSS feed definitions from a dedicated YAML config file if present."""
    if path is None:
        return ()
    resolved = path.resolve()
    if not resolved.is_file():
        return ()
    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Root of rss_feeds.yaml must be a mapping.")
    feeds: list[RssFeedConfig] = []
    for item in raw.get("feeds") or ():
        if isinstance(item, dict) and item.get("url"):
            feeds.append(
                RssFeedConfig(
                    name=str(item.get("name", "News")).strip(),
                    url=str(item["url"]).strip(),
                    publisher=str(item.get("publisher", "")).strip(),
                )
            )
    return tuple(feeds)


def validate_allowed_url(
    url: str,
    allowed_domains: frozenset[str],
    *,
    is_redirect: bool = False,
) -> str:
    """Verify http/https scheme, absent credentials, and exact hostname match."""
    err_cls = BlockedRedirectError if is_redirect else BlockedDomainError
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"https", "http"}:
        raise err_cls(f"Unsupported URL scheme '{parsed.scheme}'.")
    if parsed.username or parsed.password:
        raise err_cls("URLs containing credentials are not permitted.")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host not in allowed_domains:
        raise err_cls(f"Domain '{host or 'unknown'}' is not in the web allowlist.")
    return url


class SafeHttpClient:
    """Allowlisted HTTP GET wrapper with manual redirect validation and no retries."""

    retryable: bool = False

    def __init__(
        self,
        allowed_domains: frozenset[str],
        *,
        timeout_seconds: float = 10.0,
        user_agent: str = "Swiby-OfflineAssistant/1.0 (+local-owner)",
        max_redirects: int = 3,
        http_get_fn: Callable[..., requests.Response] | None = None,
    ) -> None:
        self._allowed_domains = allowed_domains
        self._timeout = float(timeout_seconds)
        self._user_agent = user_agent
        self._max_redirects = max(0, int(max_redirects))
        self._http_get = http_get_fn if http_get_fn is not None else requests.get

    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        """Perform a single HTTP GET chain with manual allowlist checks on every redirect."""
        current_url = validate_allowed_url(url, self._allowed_domains, is_redirect=False)
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json, application/xml, text/xml;q=0.9, */*;q=0.1",
        }
        current_params = params

        for hop in range(self._max_redirects + 1):
            try:
                resp = self._http_get(
                    current_url,
                    params=current_params,
                    headers=headers,
                    timeout=self._timeout,
                    allow_redirects=False,
                )
            except requests.Timeout as exc:
                raise HttpTimeoutError(f"Request timed out after {self._timeout:.1f}s.") from exc
            except requests.ConnectionError as exc:
                raise HttpConnectionError(f"Could not connect to web host: {exc}") from exc
            except requests.RequestException as exc:
                raise HttpConnectionError(f"HTTP request failed: {exc}") from exc

            current_params = None  # Query parameters apply only to the initial request hop.
            status = int(getattr(resp, "status_code", 200))
            if status in _REDIRECT_CODES:
                if hop >= self._max_redirects:
                    raise BlockedRedirectError("Too many HTTP redirects.")
                loc = resp.headers.get("Location") or resp.headers.get("location")
                if not loc or not str(loc).strip():
                    raise BlockedRedirectError("Redirect response missing Location header.")
                next_url = urljoin(current_url, str(loc).strip())
                current_url = validate_allowed_url(
                    next_url, self._allowed_domains, is_redirect=True
                )
                continue

            if status >= 400:
                raise HttpStatusError(status, f"HTTP request returned status {status}.")
            try:
                resp.raise_for_status()
            except requests.HTTPError as exc:
                raise HttpStatusError(status or 500, str(exc)) from exc
            return resp

        raise BlockedRedirectError("Too many HTTP redirects.")

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Fetch an allowlisted URL and parse JSON object response."""
        resp = self.get(url, params=params)
        try:
            data = resp.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise InvalidResponseError(f"Invalid JSON response from server: {exc}") from exc
        if not isinstance(data, dict):
            raise InvalidResponseError("Expected JSON object response from server.")
        return data

    def get_text(self, url: str, params: dict[str, Any] | None = None) -> str:
        """Fetch an allowlisted URL and return decoded response text."""
        resp = self.get(url, params=params)
        return str(getattr(resp, "text", "") or "")

    def get_xml(self, url: str, params: dict[str, Any] | None = None) -> ET.Element:
        """Fetch an allowlisted URL and parse XML/RSS root element."""
        xml_text = self.get_text(url, params=params)
        if not xml_text.strip():
            raise InvalidResponseError("Empty XML/RSS response from server.")
        try:
            return ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise InvalidResponseError(f"Malformed XML/RSS payload: {exc}") from exc


@dataclass(frozen=True)
class CachedWebResult:
    """Result returned by CachedWebFetcher with explicit cache and age metadata."""

    cache_key: str
    source_url: str
    payload: dict[str, Any]
    fetched_at: str
    expires_at: str
    cached: bool
    stale: bool
    age_seconds: float


class CachedWebFetcher:
    """Coordinates KB web_cache lookups, live fetches, and honest offline fallback."""

    def __init__(
        self,
        kb: KnowledgeBase,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._kb = kb
        self._now = now_fn if now_fn is not None else (lambda: datetime.now(timezone.utc))

    def fetch(
        self,
        *,
        cache_key: str,
        ttl_seconds: int,
        fetch_fn: Callable[[], tuple[str, dict[str, Any]]],
        allow_stale_offline: bool = True,
    ) -> CachedWebResult:
        """Return valid cache hit, live fetch result, or offline fallback if usable."""
        now = self._now()
        cached: WebCacheEntry | None = self._kb.get_web_cache(cache_key)
        if cached is not None and not cached.is_expired(now=now):
            return CachedWebResult(
                cache_key=cached.cache_key,
                source_url=cached.source_url,
                payload=cached.payload,
                fetched_at=cached.fetched_at,
                expires_at=cached.expiry_datetime().isoformat(),
                cached=True,
                stale=False,
                age_seconds=cached.age_seconds(now=now),
            )

        try:
            source_url, payload = fetch_fn()
        except BlockedDomainError:
            raise
        except (WebClientError, requests.RequestException, TimeoutError, OSError, ValueError) as exc:
            if cached is not None and allow_stale_offline:
                return CachedWebResult(
                    cache_key=cached.cache_key,
                    source_url=cached.source_url,
                    payload=cached.payload,
                    fetched_at=cached.fetched_at,
                    expires_at=cached.expiry_datetime().isoformat(),
                    cached=True,
                    stale=True,
                    age_seconds=cached.age_seconds(now=now),
                )
            if isinstance(exc, (HttpTimeoutError, HttpConnectionError, requests.RequestException, TimeoutError, OSError)):
                raise OfflineUnavailableError(
                    f"Information is unavailable offline ({exc})."
                ) from exc
            raise

        entry = self._kb.set_web_cache(
            cache_key=cache_key,
            source_url=source_url,
            payload=payload,
            ttl_seconds=ttl_seconds,
            fetched_at=now.isoformat(),
        )
        return CachedWebResult(
            cache_key=entry.cache_key,
            source_url=entry.source_url,
            payload=entry.payload,
            fetched_at=entry.fetched_at,
            expires_at=entry.expires_at,
            cached=False,
            stale=False,
            age_seconds=0.0,
        )


def duckduckgo_text_search(
    query: str,
    *,
    timeout_seconds: float,
    allowed_domains: frozenset[str],
    max_results: int = 5,
) -> list[dict[str, str]]:
    """Isolated single-call wrapper for ddgs (Phase B search-provider exception).

    Network exception notice: ``ddgs.DDGS`` performs HTTP calls directly via
    ``primp`` rather than ``SafeHttpClient``. To enforce Swiby's allowlist and
    anti-browsing guarantees:
    - Search-provider hostnames must be explicitly present in ``allowed_domains``.
    - Forces ``backend="duckduckgo,wikipedia"`` rather than ``"auto"`` (which
      may contact Bing, Google, Brave, Yahoo, etc.).
    - Uses a strict timeout, performs zero retry loops, and never fetches result URLs.
    """
    validate_allowed_url("https://html.duckduckgo.com/", allowed_domains)
    validate_allowed_url("https://duckduckgo.com/", allowed_domains)
    validate_allowed_url("https://en.wikipedia.org/", allowed_domains)

    try:
        from ddgs import DDGS
        from ddgs.exceptions import (
            DDGSException,
            RatelimitException,
            TimeoutException,
        )
    except ImportError as exc:
        raise SearchProviderError(
            "ddgs package is not installed in this environment."
        ) from exc

    timeout_int = int(max(1, round(timeout_seconds)))
    try:
        raw_results = list(
            DDGS(timeout=timeout_int).text(
                query,
                backend="duckduckgo,wikipedia",
                max_results=max(1, int(max_results)),
            )
        )
    except RatelimitException as exc:
        raise SearchRateLimitError(
            "DuckDuckGo rate limit reached; please wait before searching again."
        ) from exc
    except TimeoutException as exc:
        raise HttpTimeoutError(
            f"DuckDuckGo search timed out after {timeout_seconds:.1f}s."
        ) from exc
    except DDGSException as exc:
        raise SearchProviderError(f"DuckDuckGo search error: {exc}") from exc
    except Exception as exc:
        raise SearchProviderError(f"DuckDuckGo search failed: {exc}") from exc

    results: list[dict[str, str]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title", "")),
                "body": str(item.get("body", "")),
                "href": str(item.get("href", "")),
            }
        )
    return results
