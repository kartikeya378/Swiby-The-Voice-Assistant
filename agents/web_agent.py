"""Web agent: strictly domain-allowlisted public no-key APIs with KB TTL caching."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Any, Callable, Sequence
from urllib.parse import quote, urlparse
import xml.etree.ElementTree as ET

import requests

from agents.web_client import (
    BlockedDomainError,
    CachedWebFetcher,
    CachedWebResult,
    HttpStatusError,
    InvalidResponseError,
    OfflineUnavailableError,
    RssFeedConfig,
    SafeHttpClient,
    SearchProviderError,
    SearchRateLimitError,
    WebAllowlist,
    WebClientError,
    duckduckgo_text_search,
    first_n_sentences,
    format_age,
    format_terminal_output,
    load_rss_feeds,
    load_web_allowlist,
    sanitize_untrusted_text,
)
from agents.web_research import (
    FACT_CHECK_DISCLAIMER,
    INSUFFICIENT_INFO_MSG,
    render_compare,
    render_explain,
    render_fact_check,
    render_pros_cons,
    render_research,
)
from core.config import WebAgentConfig
from kb.store import KnowledgeBase
from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with heavy hail",
}

_clean_untrusted_text = sanitize_untrusted_text


_SEARCH_SESSION_TTL_SECONDS = 300.0

_ORDINAL_MAP: dict[str, int] = {
    "first": 0,
    "1st": 0,
    "one": 0,
    "second": 1,
    "2nd": 1,
    "two": 1,
    "third": 2,
    "3rd": 2,
    "three": 2,
    "fourth": 3,
    "4th": 3,
    "four": 3,
    "fifth": 4,
    "5th": 4,
    "five": 4,
}

_FOLLOWUP_ORDINAL_RE = re.compile(
    r"^(?:tell me more about|explain|read|show|more about|details?(?: on| about)?|what about)"
    r"(?: the)?\s+(?P<ordinal>first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last)"
    r"\s+(?:result|one|link|entry|item)[.!?]*$",
    flags=re.IGNORECASE,
)
_FOLLOWUP_NEXT_RE = re.compile(
    r"^(?:show me |give me |what about )?(?:the )?(?P<next>another|next)(?:\s+(?:result|one))?[.!?]*$",
    flags=re.IGNORECASE,
)
_FOLLOWUP_CURRENT_RE = re.compile(
    r"^(?:tell me more about|explain)(?: that| it)[.!?]*$",
    flags=re.IGNORECASE,
)


@dataclass
class WebSearchSession:
    """Short-lived (5 minute) state of retrieved DuckDuckGo results for follow-ups."""

    query: str
    results: tuple[dict[str, str], ...]
    fetched_at: str
    source_url: str
    last_interaction: datetime
    cursor: int = 0


def _first_sentence(text: str) -> str:
    return first_n_sentences(text, count=1, max_chars=240)


def _first_two_sentences(text: str) -> str:
    return first_n_sentences(text, count=2, max_chars=240)


class WebAgent(Agent):
    """Handles allowlisted no-key public web queries, RSS news, and user web preferences."""

    name = "web"
    risk_level: RiskLevel = "low"
    read_only: bool = True
    retryable: bool = False
    intents = (
        "web_weather",
        "web_wikipedia",
        "web_search",
        "web_search_followup",
        "web_explain",
        "web_compare",
        "web_research",
        "web_fact_check",
        "web_pros_cons",
        "web_news",
        "web_set_preference",
        "web_get_preference",
    )

    def __init__(
        self,
        config: WebAgentConfig,
        kb: KnowledgeBase,
        allowlist: WebAllowlist | None = None,
        http_get_fn: Callable[..., requests.Response] | None = None,
        ddg_search_fn: Callable[[str, float, int], list[dict[str, str]]] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        printer: Callable[[str], None] = print,
    ) -> None:
        self._config = config
        self._kb = kb
        self._allowlist = (
            allowlist if allowlist is not None else load_web_allowlist(config.allowlist_path)
        )
        file_feeds = (
            load_rss_feeds(config.rss_feeds_path)
            if allowlist is None
            else ()
        )
        self._rss_feeds: tuple[RssFeedConfig, ...] = self._merge_feeds(
            self._allowlist.rss_feeds, file_feeds
        )
        self._http = SafeHttpClient(
            self._allowlist.allowed_domains,
            timeout_seconds=config.timeout_seconds,
            user_agent=config.user_agent,
            http_get_fn=http_get_fn,
        )
        self._ddg_search = ddg_search_fn
        self._now = now_fn if now_fn is not None else (lambda: datetime.now(timezone.utc))
        self._fetcher = CachedWebFetcher(kb=kb, now_fn=self._now)
        self._print = printer
        self._search_session: WebSearchSession | None = None

    def has_active_search_session(self) -> bool:
        """Return True only while a search session exists within the 5-minute TTL."""
        if self._search_session is None or not self._search_session.results:
            return False
        now = self._now()
        last = self._search_session.last_interaction
        if last.tzinfo is None and now.tzinfo is not None:
            last = last.replace(tzinfo=now.tzinfo)
        elif now.tzinfo is None and last.tzinfo is not None:
            now = now.replace(tzinfo=last.tzinfo)
        elapsed = (now - last).total_seconds()
        if elapsed > _SEARCH_SESSION_TTL_SECONDS:
            self._search_session = None
            return False
        return True

    def match_search_followup(self, transcript: str) -> dict[str, Any] | None:
        """Match search follow-up phrases only when an active 5-minute search session exists."""
        if not self.has_active_search_session():
            return None
        cleaned = re.sub(r"\s+", " ", transcript.strip())
        if not cleaned:
            return None

        ord_hit = _FOLLOWUP_ORDINAL_RE.match(cleaned)
        if ord_hit:
            tok = ord_hit.group("ordinal").lower()
            if tok == "last":
                return {"index": -1}
            return {"index": _ORDINAL_MAP[tok]}

        if _FOLLOWUP_NEXT_RE.match(cleaned):
            return {"advance": True}

        if _FOLLOWUP_CURRENT_RE.match(cleaned):
            return {"index": self._search_session.cursor if self._search_session else 0}

        return None

    @staticmethod
    def _merge_feeds(
        primary: Sequence[RssFeedConfig],
        secondary: Sequence[RssFeedConfig],
    ) -> tuple[RssFeedConfig, ...]:
        seen: set[str] = set()
        merged: list[RssFeedConfig] = []
        for feed in (*primary, *secondary):
            key = feed.url.strip()
            if key and key not in seen:
                seen.add(key)
                merged.append(feed)
        return tuple(merged)

    def _default_city(self) -> str:
        val = self._kb.get_preference("city")
        if val and val.strip():
            return val.strip()
        return self._config.default_city.strip()

    def _emit_details(self, details: str) -> None:
        if details.strip():
            self._print(details)

    def _run_cached_query(
        self,
        *,
        cache_key: str,
        ttl_seconds: int,
        fetch_fn: Callable[[], tuple[str, dict[str, Any]]],
        render_fn: Callable[[dict[str, Any], CachedWebResult], tuple[str, str]],
    ) -> AgentResult:
        """Serve fresh KB cache, fetch live from allowlisted source, or speak aged cache offline."""
        try:
            res: CachedWebResult = self._fetcher.fetch(
                cache_key=cache_key,
                ttl_seconds=ttl_seconds,
                fetch_fn=fetch_fn,
                allow_stale_offline=True,
            )
        except BlockedDomainError as exc:
            return AgentResult(
                False,
                f"Blocked by web domain allowlist: {exc}",
                {"_non_retryable": True},
            )
        except OfflineUnavailableError as exc:
            return AgentResult(
                False,
                f"Information is unavailable offline: {exc}",
                {"_non_retryable": True},
            )
        except (SearchRateLimitError, SearchProviderError) as exc:
            return AgentResult(
                False,
                str(exc),
                {"_non_retryable": True},
            )
        except (WebClientError, requests.RequestException, TimeoutError, OSError, ValueError) as exc:
            return AgentResult(
                False,
                f"Web request could not be completed: {exc}",
                {"_non_retryable": True},
            )

        spoken, details = render_fn(res.payload, res)
        self._emit_details(details)
        if res.cached and res.stale:
            age_str = format_age(res.age_seconds)
            return AgentResult(
                True,
                f"Offline, using cached result from {age_str} ago. {spoken}",
                {
                    "untrusted": True,
                    "_non_retryable": True,
                    "cached": True,
                    "stale": True,
                    "age_seconds": res.age_seconds,
                    "fetched_at": res.fetched_at,
                    "expires_at": res.expires_at,
                    "source_url": res.source_url,
                    **res.payload,
                },
            )

        if res.cached:
            age_str = format_age(res.age_seconds)
            return AgentResult(
                True,
                f"From cache ({age_str} ago). {spoken}",
                {
                    "untrusted": True,
                    "_non_retryable": True,
                    "cached": True,
                    "stale": False,
                    "age_seconds": res.age_seconds,
                    "fetched_at": res.fetched_at,
                    "expires_at": res.expires_at,
                    "source_url": res.source_url,
                    **res.payload,
                },
            )

        return AgentResult(
            True,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "cached": False,
                "stale": False,
                "fetched_at": res.fetched_at,
                "expires_at": res.expires_at,
                "source_url": res.source_url,
                **res.payload,
            },
        )

    def _handle_weather(self, params: dict[str, Any]) -> AgentResult:
        raw_loc = str(params.get("location", "")).strip()
        day = str(params.get("day", "today")).strip().lower()
        if raw_loc.lower() in {"today", "tomorrow", "current", "now"}:
            day = "today" if raw_loc.lower() in {"today", "current", "now"} else "tomorrow"
            raw_loc = ""
        city = raw_loc or self._default_city()
        if not city:
            return AgentResult(
                False,
                "I don't know your default city yet. Please say 'set my city to' your city, or ask for weather in a specific city.",
                {"_non_retryable": True, "missing_preference": "city"},
            )
        day_index = 1 if day == "tomorrow" else 0
        cache_key = f"weather:{city.lower()}:{day_index}"

        def _fetch() -> tuple[str, dict[str, Any]]:
            geo_url = "https://geocoding-api.open-meteo.com/v1/search"
            geo_data = self._http.get_json(
                geo_url, params={"name": city, "count": 1, "format": "json"}
            )
            results = geo_data.get("results") or []
            if not isinstance(results, list) or not results:
                raise ValueError(f"Location '{city}' was not found.")
            top = results[0]
            if not isinstance(top, dict) or "latitude" not in top or "longitude" not in top:
                raise InvalidResponseError(f"Geocoding payload for '{city}' was incomplete.")
            lat = float(top["latitude"])
            lon = float(top["longitude"])
            resolved_name = _clean_untrusted_text(
                f"{top.get('name', city)}"
                + (f", {top['country']}" if top.get("country") else ""),
                max_len=120,
            )

            forecast_url = "https://api.open-meteo.com/v1/forecast"
            fc = self._http.get_json(
                forecast_url,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current_weather": "true",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weathercode",
                    "forecast_days": 2,
                    "timezone": "auto",
                },
            )
            daily = fc.get("daily")
            if not isinstance(daily, dict):
                raise InvalidResponseError("Weather response missing 'daily' forecast data.")
            codes = daily.get("weathercode") or []
            tmax = daily.get("temperature_2m_max") or []
            tmin = daily.get("temperature_2m_min") or []
            rain = daily.get("precipitation_probability_max") or []
            current = fc.get("current_weather") or {}
            raw_code = (
                codes[day_index]
                if day_index < len(codes) and codes[day_index] is not None
                else current.get("weathercode")
            )
            desc = (
                _WMO_WEATHER_CODES.get(int(raw_code), "variable conditions")
                if raw_code is not None
                else "variable conditions"
            )
            payload = {
                "location": resolved_name,
                "day": "tomorrow" if day_index == 1 else "today",
                "current_temp": current.get("temperature"),
                "temp_max": tmax[day_index] if day_index < len(tmax) else None,
                "temp_min": tmin[day_index] if day_index < len(tmin) else None,
                "rain_prob": rain[day_index] if day_index < len(rain) else None,
                "description": desc,
                "source_url": forecast_url,
            }
            return forecast_url, payload

        def _render(p: dict[str, Any], res: CachedWebResult) -> tuple[str, str]:
            loc = _clean_untrusted_text(str(p.get("location", city)), 100)
            day_label = str(p.get("day", "today"))
            desc = _clean_untrusted_text(str(p.get("description", "variable conditions")), 80)
            tmax = p.get("temp_max")
            tmin = p.get("temp_min")
            cur = p.get("current_temp")
            rain = p.get("rain_prob")
            rain_clause = f", precipitation chance {rain}%" if rain is not None else ""
            if day_label == "today" and cur is not None:
                spoken = (
                    f"According to Open-Meteo, in {loc} right now it is {cur} degrees Celsius with {desc}. "
                    f"High {tmax}, low {tmin}{rain_clause}."
                )
            else:
                spoken = (
                    f"According to Open-Meteo, {day_label} in {loc} is {desc}, "
                    f"with a high of {tmax} and low of {tmin} degrees Celsius{rain_clause}."
                )
            summary_body = (
                f"{desc}; current={cur}C, high={tmax}C, low={tmin}C"
                + (f", rain={rain}%" if rain is not None else "")
            )
            details = format_terminal_output(
                title=f"Weather for {loc} ({day_label})",
                text=summary_body,
                source_name="Open-Meteo",
                url=res.source_url,
                fetched_at=res.fetched_at,
                cached=res.cached,
                stale=res.stale,
                age_seconds=res.age_seconds if res.cached else None,
                metadata={
                    "day": day_label,
                    "current_C": cur,
                    "high_C": tmax,
                    "low_C": tmin,
                    "rain_pct": rain,
                },
            )
            return spoken, details

        return self._run_cached_query(
            cache_key=cache_key,
            ttl_seconds=self._config.weather_ttl_seconds,
            fetch_fn=_fetch,
            render_fn=_render,
        )

    @staticmethod
    def _fallback_phrase_extract(transcript: str, prefix_re: str) -> str:
        """Recover topic/query/claim when Tier 2/3 matching omitted regex params."""
        cleaned = re.sub(r"[!?.\"]+$", "", transcript.strip())
        stripped = re.sub(prefix_re, "", cleaned, count=1, flags=re.IGNORECASE).strip()
        return stripped

    def _handle_wikipedia(self, params: dict[str, Any], context: AgentContext | None = None) -> AgentResult:
        topic = str(params.get("topic") or params.get("query") or "").strip()
        if not topic and context is not None:
            topic = self._fallback_phrase_extract(
                context.normalized_transcript or context.raw_transcript,
                r"^(?:search\s+|check\s+)?(?:wikipedia\s+(?:for|about|summary\s+of)?|explain(?:ed)?|who\s+is|who\s+was|summarize)\s+",
            )
        if not topic:
            return AgentResult(
                False,
                "Please tell me what topic to look up on Wikipedia.",
                {"_non_retryable": True},
            )
        cache_key = f"wiki:{topic.lower()}"

        def _fetch_disambiguation_options(title: str) -> list[str]:
            api_url = "https://en.wikipedia.org/w/api.php"
            try:
                api_data = self._http.get_json(
                    api_url,
                    params={
                        "action": "query",
                        "prop": "links",
                        "titles": title,
                        "plnamespace": 0,
                        "pllimit": 10,
                        "format": "json",
                    },
                )
            except (WebClientError, ValueError):
                return []
            pages = (api_data.get("query") or {}).get("pages") or {}
            if not isinstance(pages, dict):
                return []
            opts: list[str] = []
            for page in pages.values():
                if not isinstance(page, dict):
                    continue
                for link in page.get("links") or []:
                    if isinstance(link, dict) and link.get("title"):
                        clean_opt = _clean_untrusted_text(link["title"], 120)
                        if clean_opt and clean_opt not in opts:
                            opts.append(clean_opt)
            return opts[:8]

        def _fetch() -> tuple[str, dict[str, Any]]:
            slug = quote(topic.replace(" ", "_"), safe="")
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
            body = self._http.get_json(url)
            page_type = str(body.get("type", "")).strip().lower()
            title = _clean_untrusted_text(str(body.get("title", topic)), max_len=120)
            extract = _clean_untrusted_text(str(body.get("extract", "")), max_len=2000)
            page_url = str(
                body.get("content_urls", {}).get("desktop", {}).get("page") or url
            )

            is_disambig = page_type == "disambiguation"
            options: list[str] = []
            if is_disambig:
                raw_opts = body.get("options")
                if isinstance(raw_opts, list):
                    options = [
                        _clean_untrusted_text(o, 120)
                        for o in raw_opts
                        if _clean_untrusted_text(o, 120)
                    ][:8]
                if not options:
                    options = _fetch_disambiguation_options(title)

            if not extract and not is_disambig:
                raise ValueError(f"No Wikipedia summary found for '{topic}'.")

            return page_url, {
                "title": title,
                "extract": extract,
                "page_url": _clean_untrusted_text(page_url, 300),
                "disambiguation": is_disambig,
                "options": options,
            }

        def _render(p: dict[str, Any], res: CachedWebResult) -> tuple[str, str]:
            title = _clean_untrusted_text(str(p.get("title", topic)), 120)
            extract = _clean_untrusted_text(str(p.get("extract", "")), 2000)
            page_url = _clean_untrusted_text(str(p.get("page_url", res.source_url)), 300)
            is_disambig = bool(p.get("disambiguation", False))
            options = [
                _clean_untrusted_text(o, 120)
                for o in (p.get("options") or [])
                if _clean_untrusted_text(o, 120)
            ]

            if is_disambig:
                if options:
                    spoken = (
                        f"According to Wikipedia, {title} is a disambiguation page. "
                        f"Options include: {', '.join(options[:5])}. Please specify which one you want."
                    )
                    term_body = (
                        f"{extract}\n  Options: " + ", ".join(options)
                    ).strip()
                else:
                    spoken = (
                        f"According to Wikipedia, {title} is a disambiguation page with multiple meanings. "
                        "Please specify the exact topic you want."
                    )
                    term_body = extract or f"{title} has multiple Wikipedia entries."
                details = format_terminal_output(
                    title=f"{title} (Disambiguation)",
                    text=term_body,
                    source_name="Wikipedia",
                    url=page_url,
                    fetched_at=res.fetched_at,
                    cached=res.cached,
                    stale=res.stale,
                    age_seconds=res.age_seconds if res.cached else None,
                    metadata={"type": "disambiguation"},
                )
                return spoken, details

            spoken_first = _first_sentence(extract)
            spoken = (
                f"According to Wikipedia, {spoken_first}"
                if spoken_first
                else f"Found Wikipedia entry for {title}."
            )
            details = format_terminal_output(
                title=title,
                text=extract,
                source_name="Wikipedia",
                url=page_url,
                fetched_at=res.fetched_at,
                cached=res.cached,
                stale=res.stale,
                age_seconds=res.age_seconds if res.cached else None,
            )
            return spoken, details

        return self._run_cached_query(
            cache_key=cache_key,
            ttl_seconds=self._config.wikipedia_ttl_seconds,
            fetch_fn=_fetch,
            render_fn=_render,
        )

    def _run_ddg_search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Invoke the isolated DuckDuckGo wrapper (or injected test double)."""
        if self._ddg_search is not None:
            return self._ddg_search(query, self._config.timeout_seconds, max_results)
        return duckduckgo_text_search(
            query,
            timeout_seconds=self._config.timeout_seconds,
            allowed_domains=self._allowlist.allowed_domains,
            max_results=max_results,
        )

    @staticmethod
    def _dedupe_and_score_results(
        query: str, raw_items: Sequence[dict[str, str]], limit: int = 5
    ) -> list[dict[str, Any]]:
        """Remove duplicate URLs/titles while preserving DuckDuckGo's order and scoring overlap."""
        q_tokens = {tok for tok in re.findall(r"[a-z0-9]{2,}", query.lower())}
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        cleaned_items: list[dict[str, Any]] = []

        for item in raw_items:
            title = _clean_untrusted_text(item.get("title", ""), 160)
            body = _clean_untrusted_text(item.get("body", ""), 420)
            href = _clean_untrusted_text(item.get("href", ""), 320)
            if not title and not href:
                continue

            parsed = urlparse(href)
            norm_url = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}?{parsed.query}".rstrip("?") if parsed.netloc else href.lower()
            norm_title = re.sub(r"\s+", " ", title.lower()).strip()
            if (norm_url and norm_url in seen_urls) or (norm_title and norm_title in seen_titles):
                continue
            if norm_url:
                seen_urls.add(norm_url)
            if norm_title:
                seen_titles.add(norm_title)

            text_tokens = set(re.findall(r"[a-z0-9]{2,}", f"{title} {body}".lower()))
            overlap = len(q_tokens & text_tokens) if q_tokens else 0
            keyword_score = round(overlap / len(q_tokens), 2) if q_tokens else 0.0
            domain = parsed.hostname.lower() if parsed.hostname else ""
            cleaned_items.append(
                {
                    "title": title,
                    "body": body,
                    "href": href,
                    "domain": domain,
                    "source": "DuckDuckGo",
                    "keyword_score": keyword_score,
                }
            )
            if len(cleaned_items) >= limit:
                break

        return cleaned_items

    def _handle_search(self, params: dict[str, Any], context: AgentContext | None = None) -> AgentResult:
        query = str(params.get("query", "")).strip()
        if not query and context is not None:
            query = self._fallback_phrase_extract(
                context.normalized_transcript or context.raw_transcript,
                r"^(?:search(?:\s+the\s+web)?\s+for|look\s+up|define|find\s+(?:information|websites?|pages?|articles?|results?)\s+(?:about|on|explaining|for)|what\s+(?:is|are)(?:\s+the\s+(?:advantages|benefits)\s+of)?|tell\s+me\s+about)\s+",
            )
        if not query:
            return AgentResult(
                False,
                "Please tell me what you want to search for.",
                {"_non_retryable": True},
            )
        norm_query = re.sub(r"\s+", " ", query.lower())
        cache_key = f"ddg:{norm_query}"

        def _fetch() -> tuple[str, dict[str, Any]]:
            items = self._run_ddg_search(query, max_results=5)
            cleaned = self._dedupe_and_score_results(query, items, limit=5)
            if not cleaned:
                raise ValueError(f"No DuckDuckGo search results found for '{query}'.")
            return "https://html.duckduckgo.com/", {"query": query, "results": cleaned}

        def _render(p: dict[str, Any], res: CachedWebResult) -> tuple[str, str]:
            results = p.get("results") or []
            self._search_session = WebSearchSession(
                query=str(p.get("query", query)),
                results=tuple(results),
                fetched_at=res.fetched_at,
                source_url=res.source_url,
                last_interaction=self._now(),
                cursor=0,
            )
            top = results[0] if results else {}
            top_title = _clean_untrusted_text(str(top.get("title", "")), 140)
            top_snippet = _first_sentence(str(top.get("body", "")))
            if top_snippet:
                spoken = f"According to DuckDuckGo, the top result is {top_title}. {top_snippet}"
            else:
                spoken = f"According to DuckDuckGo, the top result is {top_title}."

            lines: list[str] = []
            for i, item in enumerate(results, start=1):
                lines.append(
                    f"{i}. {item.get('title', '')}\n"
                    f"    Snippet: {item.get('body', '')}\n"
                    f"    Source: {item.get('source', 'DuckDuckGo')} | URL: {item.get('href', '')} "
                    f"| keyword_score={item.get('keyword_score', 0.0)}"
                )
            details = format_terminal_output(
                title=f"DuckDuckGo Search: {query}",
                text="\n".join(lines),
                source_name="DuckDuckGo",
                url=res.source_url,
                fetched_at=res.fetched_at,
                cached=res.cached,
                stale=res.stale,
                age_seconds=res.age_seconds if res.cached else None,
                metadata={"results": len(results), "fetched_urls": False},
            )
            return spoken, details

        try:
            return self._run_cached_query(
                cache_key=cache_key,
                ttl_seconds=self._config.search_ttl_seconds,
                fetch_fn=_fetch,
                render_fn=_render,
            )
        except (SearchRateLimitError, SearchProviderError) as exc:
            return AgentResult(False, str(exc), {"_non_retryable": True})

    def _handle_search_followup(self, params: dict[str, Any]) -> AgentResult:
        if not self.has_active_search_session() or self._search_session is None:
            return AgentResult(
                False,
                "There is no active web search session.",
                {"_non_retryable": True},
            )
        session = self._search_session
        results = session.results
        if params.get("advance"):
            idx = session.cursor + 1
            if idx >= len(results):
                session.last_interaction = self._now()
                return AgentResult(
                    False,
                    f"I only retrieved {len(results)} results for {session.query}.",
                    {"_non_retryable": True},
                )
        else:
            raw_idx = int(params.get("index", 0))
            idx = (len(results) - 1) if raw_idx == -1 else raw_idx

        if idx < 0 or idx >= len(results):
            session.last_interaction = self._now()
            return AgentResult(
                False,
                f"Result number {idx + 1} is not available; only {len(results)} results were retrieved.",
                {"_non_retryable": True},
            )

        session.cursor = idx
        session.last_interaction = self._now()
        item = results[idx]
        title = _clean_untrusted_text(str(item.get("title", "")), 160)
        body = _clean_untrusted_text(str(item.get("body", "")), 420)
        href = _clean_untrusted_text(str(item.get("href", "")), 320)
        source = _clean_untrusted_text(str(item.get("source", "DuckDuckGo")), 60)

        first_line = _first_sentence(body)
        spoken = (
            f"Result {idx + 1} from {source} is {title}. {first_line}"
            if first_line
            else f"Result {idx + 1} from {source} is {title}."
        )
        details = format_terminal_output(
            title=f"Search Result #{idx + 1}: {title}",
            text=body or "(no snippet available)",
            source_name=source,
            url=href,
            fetched_at=session.fetched_at,
            cached=True,
            stale=False,
            metadata={"query": session.query, "result_index": idx + 1, "url_fetched": False},
        )
        self._emit_details(details)
        return AgentResult(
            True,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "result_index": idx + 1,
                "title": title,
                "snippet": body,
                "href": href,
                "source": source,
                "url_fetched": False,
            },
        )

    def _parse_rss_items(
        self,
        root: ET.Element,
        feed_name: str,
    ) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        # Standard RSS 2.0: channel/item
        for elem in root.findall(".//item"):
            title_el = elem.find("title")
            link_el = elem.find("link")
            pub_el = elem.find("pubDate")
            desc_el = elem.find("description")
            if title_el is not None and title_el.text:
                title = _clean_untrusted_text(title_el.text, 180)
                if not title:
                    continue
                items.append(
                    {
                        "feed": _clean_untrusted_text(feed_name, 80),
                        "title": title,
                        "link": _clean_untrusted_text(
                            link_el.text if link_el is not None and link_el.text else "", 260
                        ),
                        "published": _clean_untrusted_text(
                            pub_el.text if pub_el is not None and pub_el.text else "", 60
                        ),
                        "description": _clean_untrusted_text(
                            desc_el.text if desc_el is not None and desc_el.text else "", 300
                        ),
                    }
                )
        if items:
            return items

        # Atom feed fallback
        ns = "{http://www.w3.org/2005/Atom}"
        for elem in root.findall(f".//{ns}entry"):
            title_el = elem.find(f"{ns}title")
            link_el = elem.find(f"{ns}link")
            pub_el = elem.find(f"{ns}published")
            if pub_el is None:
                pub_el = elem.find(f"{ns}updated")
            summary_el = elem.find(f"{ns}summary")
            if title_el is not None and title_el.text:
                title = _clean_untrusted_text(title_el.text, 180)
                if not title:
                    continue
                href = link_el.attrib.get("href", "") if link_el is not None else ""
                items.append(
                    {
                        "feed": _clean_untrusted_text(feed_name, 80),
                        "title": title,
                        "link": _clean_untrusted_text(href, 260),
                        "published": _clean_untrusted_text(
                            pub_el.text if pub_el is not None and pub_el.text else "", 60
                        ),
                        "description": _clean_untrusted_text(
                            summary_el.text if summary_el is not None and summary_el.text else "", 300
                        ),
                    }
                )
        return items

    def _handle_news(self, params: dict[str, Any]) -> AgentResult:
        topic = str(params.get("topic", "")).strip().lower()
        feeds = self._rss_feeds
        if not feeds:
            return AgentResult(
                False,
                "No approved RSS feeds are configured yet.",
                {"_non_retryable": True},
            )

        cache_key = f"news:{topic or 'top'}"

        def _fetch() -> tuple[str, dict[str, Any]]:
            all_items: list[dict[str, str]] = []
            seen_titles: set[str] = set()
            used_url = feeds[0].url
            for feed in feeds:
                root = self._http.get_xml(feed.url)
                parsed = self._parse_rss_items(root, feed.name)
                if topic:
                    parsed = [
                        it
                        for it in parsed
                        if topic in it["title"].lower() or topic in it["description"].lower()
                    ]
                for item in parsed:
                    norm_title = re.sub(r"\s+", " ", item["title"].lower()).strip()
                    if norm_title and norm_title not in seen_titles:
                        seen_titles.add(norm_title)
                        all_items.append(item)
                        used_url = feed.url
            if not all_items:
                raise ValueError("No matching news headlines were returned by configured RSS feeds.")
            return used_url, {"headlines": all_items[:5], "topic": topic}

        def _render(p: dict[str, Any], res: CachedWebResult) -> tuple[str, str]:
            headlines = p.get("headlines") or []
            spoken_parts: list[str] = []
            for h in headlines[:3]:
                title = _clean_untrusted_text(str(h.get("title", "")), 140)
                src = _clean_untrusted_text(str(h.get("feed", "")), 50)
                if title:
                    spoken_parts.append(f"{title} ({src})" if src else title)
            spoken = (
                "Top RSS headlines: " + "; ".join(spoken_parts) + "."
                if spoken_parts
                else "No headlines available."
            )
            lines: list[str] = []
            for idx, h in enumerate(headlines, start=1):
                pub = f" | Date: {h['published']}" if h.get("published") else ""
                desc = f"\n    {h['description']}" if h.get("description") else ""
                lines.append(
                    f"{idx}. [{h.get('feed', '')}] {h.get('title', '')}{pub}\n    URL: {h.get('link', '')}{desc}"
                )
            details = format_terminal_output(
                title="RSS News Headlines",
                text="\n".join(lines),
                source_name="Configured RSS Feeds",
                url=res.source_url,
                fetched_at=res.fetched_at,
                cached=res.cached,
                stale=res.stale,
                age_seconds=res.age_seconds if res.cached else None,
            )
            return spoken, details

        return self._run_cached_query(
            cache_key=cache_key,
            ttl_seconds=self._config.news_ttl_seconds,
            fetch_fn=_fetch,
            render_fn=_render,
        )

    def _handle_set_preference(self, params: dict[str, Any]) -> AgentResult:
        city = str(params.get("city", "")).strip()
        if city:
            self._kb.set_preference("city", city)
            return AgentResult(
                True,
                f"Default city set to {city}.",
                {"city": city, "_non_retryable": True},
            )

        return AgentResult(
            False,
            "Please specify a default city preference.",
            {"_non_retryable": True},
        )

    def _handle_get_preference(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        pref_key = str(params.get("pref_key", "")).strip().lower()
        if not pref_key:
            text_l = (context.normalized_transcript or context.raw_transcript).lower()
            if "city" in text_l:
                pref_key = "city"

        if pref_key == "city":
            city = self._default_city()
            if not city:
                return AgentResult(
                    False,
                    "You haven't set a default city yet. Say 'set my city to' followed by your city.",
                    {"_non_retryable": True, "missing_preference": "city"},
                )
            return AgentResult(
                True,
                f"Your default city is {city}.",
                {"city": city, "_non_retryable": True},
            )

        return AgentResult(
            False,
            "Please ask about your default city.",
            {"_non_retryable": True},
        )

    def _retrieve_wiki_optional(self, topic: str) -> dict[str, Any] | None:
        """Retrieve cached or live Wikipedia summary payload, returning None when absent."""
        clean_topic = topic.strip()
        if not clean_topic:
            return None
        res = self._handle_wikipedia({"topic": clean_topic})
        if res.success:
            return dict(res.data)
        if "allowlist" in res.message.lower():
            raise BlockedDomainError(res.message)
        return None

    def _retrieve_ddg_optional(self, query: str) -> list[dict[str, Any]]:
        """Retrieve cached or live DuckDuckGo results without fetching result URLs."""
        clean_query = query.strip()
        if not clean_query:
            return []
        cache_key = f"ddg:{re.sub(r'[ ]+', ' ', clean_query.lower())}"
        try:
            cached = self._fetcher.fetch(
                cache_key=cache_key,
                ttl_seconds=self._config.search_ttl_seconds,
                fetch_fn=lambda: (
                    "https://html.duckduckgo.com/",
                    {
                        "query": clean_query,
                        "results": self._dedupe_and_score_results(
                            clean_query, self._run_ddg_search(clean_query, max_results=5), limit=5
                        ),
                    },
                ),
                allow_stale_offline=True,
            )
            return list(cached.payload.get("results") or [])
        except BlockedDomainError:
            raise
        except (WebClientError, requests.RequestException, TimeoutError, OSError, ValueError):
            return []

    def _handle_explain(self, params: dict[str, Any]) -> AgentResult:
        topic = str(params.get("topic") or params.get("query") or "").strip()
        if not topic:
            return AgentResult(False, INSUFFICIENT_INFO_MSG, {"_non_retryable": True})
        try:
            wiki = self._retrieve_wiki_optional(topic)
            ddg = self._retrieve_ddg_optional(topic)
        except BlockedDomainError as exc:
            return AgentResult(False, f"Blocked by web domain allowlist: {exc}", {"_non_retryable": True})

        ok, spoken, details = render_explain(topic, wiki, ddg)
        self._emit_details(details)
        return AgentResult(
            ok,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "mode": "explain",
                "topic": topic,
                "wikipedia": wiki,
                "search_results": ddg,
                "url_fetched": False,
            },
        )

    def _handle_compare(self, params: dict[str, Any]) -> AgentResult:
        sub_a = str(params.get("subject_a", "")).strip()
        sub_b = str(params.get("subject_b", "")).strip()
        if not sub_a or not sub_b:
            return AgentResult(False, INSUFFICIENT_INFO_MSG, {"_non_retryable": True})
        try:
            wiki_a = self._retrieve_wiki_optional(sub_a)
            ddg_a = self._retrieve_ddg_optional(sub_a)
            wiki_b = self._retrieve_wiki_optional(sub_b)
            ddg_b = self._retrieve_ddg_optional(sub_b)
        except BlockedDomainError as exc:
            return AgentResult(False, f"Blocked by web domain allowlist: {exc}", {"_non_retryable": True})

        ok, spoken, details = render_compare(sub_a, wiki_a, ddg_a, sub_b, wiki_b, ddg_b)
        self._emit_details(details)
        return AgentResult(
            ok,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "mode": "compare",
                "subject_a": sub_a,
                "subject_b": sub_b,
                "results_a": {"wikipedia": wiki_a, "search_results": ddg_a},
                "results_b": {"wikipedia": wiki_b, "search_results": ddg_b},
                "url_fetched": False,
            },
        )

    def _handle_research(self, params: dict[str, Any]) -> AgentResult:
        topic = str(params.get("topic") or params.get("query") or "").strip()
        if not topic:
            return AgentResult(False, INSUFFICIENT_INFO_MSG, {"_non_retryable": True})
        try:
            wiki = self._retrieve_wiki_optional(topic)
            ddg = self._retrieve_ddg_optional(topic)
        except BlockedDomainError as exc:
            return AgentResult(False, f"Blocked by web domain allowlist: {exc}", {"_non_retryable": True})

        ok, spoken, details = render_research(topic, wiki, ddg)
        self._emit_details(details)
        return AgentResult(
            ok,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "mode": "research",
                "topic": topic,
                "wikipedia": wiki,
                "search_results": ddg,
                "url_fetched": False,
            },
        )

    def _handle_fact_check(self, params: dict[str, Any]) -> AgentResult:
        claim = str(params.get("claim") or params.get("query") or "").strip()
        if not claim:
            return AgentResult(
                False,
                f"{INSUFFICIENT_INFO_MSG} {FACT_CHECK_DISCLAIMER}",
                {"_non_retryable": True},
            )
        try:
            ddg = self._retrieve_ddg_optional(claim)
        except BlockedDomainError as exc:
            return AgentResult(False, f"Blocked by web domain allowlist: {exc}", {"_non_retryable": True})

        ok, spoken, details = render_fact_check(claim, ddg)
        self._emit_details(details)
        return AgentResult(
            ok,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "mode": "fact_check",
                "claim": claim,
                "sources": ddg,
                "disclaimer": FACT_CHECK_DISCLAIMER,
                "url_fetched": False,
            },
        )

    def _handle_pros_cons(self, params: dict[str, Any], context: AgentContext | None = None) -> AgentResult:
        topic = str(params.get("topic") or params.get("query") or "").strip()
        if not topic and context is not None:
            topic = self._fallback_phrase_extract(
                context.normalized_transcript or context.raw_transcript,
                r"^(?:what\s+are\s+|water\s+|or\s+)?(?:the\s+)?(?:advantages?|advantageous|pros|benefits)\s+and\s+(?:disadvantages?|disadvantageous|cons|drawbacks)\s+of\s+",
            )
        if not topic:
            return AgentResult(False, INSUFFICIENT_INFO_MSG, {"_non_retryable": True})
        try:
            wiki = self._retrieve_wiki_optional(topic)
            ddg = self._retrieve_ddg_optional(f"{topic} advantages disadvantages")
        except BlockedDomainError as exc:
            return AgentResult(False, f"Blocked by web domain allowlist: {exc}", {"_non_retryable": True})

        ok, spoken, details = render_pros_cons(topic, wiki, ddg)
        self._emit_details(details)
        return AgentResult(
            ok,
            spoken,
            {
                "untrusted": True,
                "_non_retryable": True,
                "mode": "pros_cons",
                "topic": topic,
                "wikipedia": wiki,
                "search_results": ddg,
                "url_fetched": False,
            },
        )

    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        """Dispatch a web intent using strictly allowlisted sources and untrusted data handling."""
        intent = context.intent or str(params.get("_intent", ""))
        if intent == "web_weather":
            return self._handle_weather(params)
        if intent == "web_wikipedia":
            return self._handle_wikipedia(params, context)
        if intent == "web_search":
            return self._handle_search(params, context)
        if intent == "web_search_followup":
            return self._handle_search_followup(params)
        if intent == "web_explain":
            return self._handle_explain(params)
        if intent == "web_compare":
            return self._handle_compare(params)
        if intent == "web_research":
            return self._handle_research(params)
        if intent == "web_fact_check":
            return self._handle_fact_check(params)
        if intent == "web_pros_cons":
            return self._handle_pros_cons(params, context)
        if intent == "web_news":
            return self._handle_news(params)
        if intent == "web_set_preference":
            return self._handle_set_preference(params)
        if intent == "web_get_preference":
            return self._handle_get_preference(params, context)
        return AgentResult(False, f"Unsupported web intent: {intent}", {"_non_retryable": True})
