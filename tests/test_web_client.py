"""Phase A1 unit tests for SafeHttpClient, domain/redirect validation, cache TTL, offline fallback, and sanitization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import requests

from agents.web_client import (
    BlockedDomainError,
    BlockedRedirectError,
    CachedWebFetcher,
    HttpConnectionError,
    HttpStatusError,
    HttpTimeoutError,
    InvalidResponseError,
    OfflineUnavailableError,
    SafeHttpClient,
    format_age,
    format_terminal_output,
    sanitize_untrusted_text,
    validate_allowed_url,
)
from kb.store import KnowledgeBase


class _FakeHttpResp:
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
        self._json = json_data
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


def test_validate_allowed_url_blocks_unapproved_domains_subdomains_and_credentials() -> None:
    allowed = frozenset({"api.open-meteo.com", "en.wikipedia.org"})
    assert (
        validate_allowed_url("https://en.wikipedia.org/api/rest_v1/page/summary/Python", allowed)
        == "https://en.wikipedia.org/api/rest_v1/page/summary/Python"
    )

    for bad_url in (
        "https://evil.example.com/data",
        "https://sub.en.wikipedia.org/wiki/Python",
        "https://en.wikipedia.org.evil.com/wiki/Python",
        "ftp://en.wikipedia.org/resource",
        "file:///C:/Windows/System32/drivers/etc/hosts",
        "https://user:secret@en.wikipedia.org/",
    ):
        with pytest.raises(BlockedDomainError):
            validate_allowed_url(bad_url, allowed)


def test_safe_http_client_redirects_allow_approved_and_block_unapproved() -> None:
    allowed = frozenset({"en.wikipedia.org", "api.open-meteo.com"})
    hops: list[str] = []

    def _same_and_approved_redirect(url: str, **_kwargs: Any) -> _FakeHttpResp:
        hops.append(url)
        if url.endswith("/Old_Title"):
            return _FakeHttpResp(
                status_code=301,
                headers={"Location": "/api/rest_v1/page/summary/New_Title"},
            )
        if url.endswith("/New_Title"):
            return _FakeHttpResp(
                status_code=302,
                headers={"Location": "https://api.open-meteo.com/v1/forecast"},
            )
        return _FakeHttpResp(status_code=200, json_data={"ok": True})

    client = SafeHttpClient(allowed, timeout_seconds=10.0, user_agent="Swiby-A1/1.0", http_get_fn=_same_and_approved_redirect)
    data = client.get_json("https://en.wikipedia.org/Old_Title")
    assert data == {"ok": True}
    assert hops == [
        "https://en.wikipedia.org/Old_Title",
        "https://en.wikipedia.org/api/rest_v1/page/summary/New_Title",
        "https://api.open-meteo.com/v1/forecast",
    ]

    # Redirect to unapproved domain must raise BlockedRedirectError
    def _evil_redirect(_url: str, **_kwargs: Any) -> _FakeHttpResp:
        return _FakeHttpResp(status_code=302, headers={"Location": "https://evil.example.com/steal"})

    evil_client = SafeHttpClient(allowed, http_get_fn=_evil_redirect)
    with pytest.raises(BlockedRedirectError):
        evil_client.get("https://en.wikipedia.org/wiki/Python")

    # Redirect without Location must raise BlockedRedirectError
    def _missing_loc(_url: str, **_kwargs: Any) -> _FakeHttpResp:
        return _FakeHttpResp(status_code=302, headers={})

    with pytest.raises(BlockedRedirectError):
        SafeHttpClient(allowed, http_get_fn=_missing_loc).get("https://en.wikipedia.org/wiki/Python")


def test_safe_http_client_enforces_no_retries_and_maps_network_and_parse_errors() -> None:
    allowed = frozenset({"api.frankfurter.app"})
    calls = [0]

    def _timeout(_url: str, **kwargs: Any) -> _FakeHttpResp:
        calls[0] += 1
        assert kwargs["timeout"] == 10.0
        assert kwargs["allow_redirects"] is False
        assert "Swiby" in kwargs["headers"]["User-Agent"]
        raise requests.Timeout("timed out")

    with pytest.raises(HttpTimeoutError):
        SafeHttpClient(allowed, timeout_seconds=10.0, http_get_fn=_timeout).get_json(
            "https://api.frankfurter.app/latest"
        )
    assert calls[0] == 1  # Strictly no retry loops

    def _conn_err(_url: str, **_kwargs: Any) -> _FakeHttpResp:
        raise requests.ConnectionError("network unreachable")

    with pytest.raises(HttpConnectionError):
        SafeHttpClient(allowed, http_get_fn=_conn_err).get("https://api.frankfurter.app/latest")

    def _http_503(_url: str, **_kwargs: Any) -> _FakeHttpResp:
        return _FakeHttpResp(status_code=503)

    with pytest.raises(HttpStatusError) as exc_info:
        SafeHttpClient(allowed, http_get_fn=_http_503).get("https://api.frankfurter.app/latest")
    assert exc_info.value.status_code == 503

    def _bad_json(_url: str, **_kwargs: Any) -> _FakeHttpResp:
        return _FakeHttpResp(status_code=200, json_error=ValueError("bad json"))

    with pytest.raises(InvalidResponseError):
        SafeHttpClient(allowed, http_get_fn=_bad_json).get_json("https://api.frankfurter.app/latest")

    def _bad_xml(_url: str, **_kwargs: Any) -> _FakeHttpResp:
        return _FakeHttpResp(status_code=200, text="<rss><unclosed></rss>")

    with pytest.raises(InvalidResponseError):
        SafeHttpClient(allowed, http_get_fn=_bad_xml).get_xml("https://api.frankfurter.app/feed")


def test_cached_web_fetcher_ttl_expiry_and_offline_fallback(tmp_path: Path) -> None:
    now = [datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)]
    fetches = [0]
    offline = [False]

    def _live_fetch() -> tuple[str, dict[str, Any]]:
        fetches[0] += 1
        if offline[0]:
            raise HttpConnectionError("no network")
        return "https://api.open-meteo.com/v1/forecast", {"temp": 28 + fetches[0]}

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        fetcher = CachedWebFetcher(kb, now_fn=lambda: now[0])

        # 1. Miss -> live fetch stored with explicit expires_at
        r1 = fetcher.fetch(cache_key="weather:test", ttl_seconds=3600, fetch_fn=_live_fetch)
        assert r1.cached is False and r1.stale is False and r1.payload == {"temp": 29}
        assert fetches[0] == 1

        # 2. Fresh cache hit 15 minutes later -> zero network calls, marked cached
        now[0] += timedelta(minutes=15)
        r2 = fetcher.fetch(cache_key="weather:test", ttl_seconds=3600, fetch_fn=_live_fetch)
        assert r2.cached is True and r2.stale is False and int(r2.age_seconds) == 900
        assert fetches[0] == 1

        # 3. Expired online -> refreshes live
        now[0] += timedelta(hours=1)
        r3 = fetcher.fetch(cache_key="weather:test", ttl_seconds=3600, fetch_fn=_live_fetch)
        assert r3.cached is False and r3.payload == {"temp": 30}
        assert fetches[0] == 2

        # 4. Expired offline -> fallback with stale=True + age_seconds (when allowed)
        now[0] += timedelta(hours=2)
        offline[0] = True
        r4 = fetcher.fetch(cache_key="weather:test", ttl_seconds=3600, fetch_fn=_live_fetch)
        assert r4.cached is True and r4.stale is True and format_age(r4.age_seconds) == "2 hours"

        # 5. Offline strict or missing cache -> raises OfflineUnavailableError
        with pytest.raises(OfflineUnavailableError):
            fetcher.fetch(
                cache_key="weather:test",
                ttl_seconds=3600,
                fetch_fn=_live_fetch,
                allow_stale_offline=False,
            )
        with pytest.raises(OfflineUnavailableError):
            fetcher.fetch(cache_key="weather:missing", ttl_seconds=3600, fetch_fn=_live_fetch)


def test_sanitize_untrusted_text_strips_ansi_control_chars_and_html() -> None:
    dirty = "\x1b[31mALERT\x1b[0m \x1b]0;EvilTitle\x07<b>Temp</b>: 28&deg;C\r\n\t\x00"
    clean = sanitize_untrusted_text(dirty)
    assert clean == "ALERT Temp : 28°C"
    assert "\x1b" not in clean and "[31m" not in clean and "\x00" not in clean

    formatted = format_terminal_output(
        title="\x1b[33mWeather\x1b[0m",
        text="Clear sky",
        source_name="Open-Meteo",
        url="https://api.open-meteo.com/v1/forecast",
        fetched_at="2026-12-10T09:00:00+00:00",
        cached=True,
        stale=False,
        age_seconds=120,
    )
    assert "[Open-Meteo | Weather]" in formatted
    assert "cached (fresh, age=2 minutes" in formatted
    assert "\x1b" not in formatted
