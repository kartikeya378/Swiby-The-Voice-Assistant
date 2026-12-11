"""Short-term rolling conversation context memory and follow-up resolution."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import time
from typing import Any, Callable

from nlu.corrector import clean_command_fillers_and_duplicates


@dataclass(frozen=True)
class ConversationTurn:
    """Single completed command turn retained in sliding context memory."""

    raw_text: str
    normalized_text: str
    intent: str
    entities: dict[str, Any] = field(default_factory=dict)
    result_message: str = ""
    success: bool = True
    timestamp: str = ""
    monotonic_at: float | None = None


@dataclass
class MediaResultSession:
    """Expiring active search-result list (up to 5 candidates) for media follow-ups."""

    service: str
    query: str
    candidates: tuple[Any, ...]
    current_index: int = 0
    expires_at: float = 0.0


_OPEN_ANAPHORA_RE = re.compile(
    r"^(?:open|launch|start|reopen)\s+(?:it|that)(?:\s+again)?$",
    flags=re.IGNORECASE,
)
_CLOSE_ANAPHORA_RE = re.compile(
    r"^(?:close|quit)\s+(?:it|that)$",
    flags=re.IGNORECASE,
)
_LOUDER_RE = re.compile(
    r"^(?:(?:make|turn)\s+it\s+)?(?:louder|higher|turn\s+it\s+up)$",
    flags=re.IGNORECASE,
)
_QUIETER_RE = re.compile(
    r"^(?:(?:make|turn)\s+it\s+)?(?:quieter|softer|lower|turn\s+it\s+down)$",
    flags=re.IGNORECASE,
)
_BRIGHTER_RE = re.compile(r"^(?:(?:make|turn)\s+it\s+)?brighter$", flags=re.IGNORECASE)
_DIMMER_RE = re.compile(r"^(?:(?:make|turn)\s+it\s+)?dimmer$", flags=re.IGNORECASE)
_TURN_UP_RE = re.compile(r"^(?:turn\s+)?it\s+up$", flags=re.IGNORECASE)
_TURN_DOWN_RE = re.compile(r"^(?:turn\s+)?it\s+down$", flags=re.IGNORECASE)
_WEATHER_DAY_RE = re.compile(
    r"^(?:what\s+about|how\s+about|and)\s+(?P<day>tomorrow|today|tonight|this\s+evening)$",
    flags=re.IGNORECASE,
)
_MEDIA_NEXT_FOLLOWUP_RE = re.compile(
    r"^(?:next|skip|next\s+one|skip\s+(?:it|that|this))$",
    flags=re.IGNORECASE,
)
_MEDIA_PREV_FOLLOWUP_RE = re.compile(
    r"^(?:previous|back|go\s+back|last\s+(?:song|track|one))$",
    flags=re.IGNORECASE,
)
_MEDIA_PAUSE_FOLLOWUP_RE = re.compile(
    r"^(?:pause|stop)\s+(?:it|that)$",
    flags=re.IGNORECASE,
)
_MEDIA_RESUME_FOLLOWUP_RE = re.compile(
    r"^(?:resume|play|continue)\s+(?:it|that)$",
    flags=re.IGNORECASE,
)
_MEDIA_PLAY_QUERY_RE = re.compile(
    r"^(?:play|put on)\s+(?P<query>.+)$",
    flags=re.IGNORECASE,
)
_MEDIA_SEARCH_QUERY_RE = re.compile(
    r"^(?:search(?:\s+for)?|look up)\s+(?!(?:my\s+)?(?:notes|knowledge|files?|the\s+web)\b)(?P<query>.+)$",
    flags=re.IGNORECASE,
)
_GENERIC_MEDIA_WORDS = frozenset(
    {
        "music",
        "audio",
        "song",
        "songs",
        "a song",
        "the song",
        "the first song",
        "something",
        "some music",
        "playback",
        "media",
        "it",
        "that",
    }
)
_ALREADY_MEDIA_SVC_RE = re.compile(r"\s+(?:on|in)\s+youtube(?:\s+music)?$", flags=re.IGNORECASE)


class ContextMemory:
    """Sliding window of the last N turns used to resolve anaphoric follow-ups."""

    def __init__(
        self,
        max_turns: int = 10,
        *,
        media_session_ttl_s: float = 600.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1.")
        if media_session_ttl_s <= 0.0:
            raise ValueError("media_session_ttl_s must be positive.")
        self._max_turns = max_turns
        self._media_session_ttl_s = float(media_session_ttl_s)
        self._clock = clock_fn if clock_fn is not None else time.monotonic
        self._turns: deque[ConversationTurn] = deque(maxlen=max_turns)
        self._media_session: MediaResultSession | None = None

    @property
    def max_turns(self) -> int:
        """Maximum number of recent turns kept in memory."""
        return self._max_turns

    @property
    def turns(self) -> tuple[ConversationTurn, ...]:
        """Ordered turns from oldest retained to newest."""
        return tuple(self._turns)

    def last_turn(self) -> ConversationTurn | None:
        """Return the most recent turn, or None if memory is empty."""
        return self._turns[-1] if self._turns else None

    def clear(self) -> None:
        """Clear all remembered turns and any active media candidate session."""
        self._turns.clear()
        self._media_session = None

    def set_media_session(
        self,
        *,
        service: str,
        query: str,
        candidates: tuple[Any, ...],
        current_index: int = 0,
        ttl_s: float | None = None,
    ) -> None:
        """Store top media candidates (max 5) with a 10-minute expiration deadline."""
        ttl = self._media_session_ttl_s if ttl_s is None else max(1.0, float(ttl_s))
        capped = tuple(candidates[:5])
        if not capped:
            self._media_session = None
            return
        safe_idx = max(0, min(current_index, len(capped) - 1))
        self._media_session = MediaResultSession(
            service=service,
            query=query,
            candidates=capped,
            current_index=safe_idx,
            expires_at=self._clock() + ttl,
        )

    def get_active_media_session(self) -> MediaResultSession | None:
        """Return the active media session if unexpired, clearing expired sessions."""
        session = self._media_session
        if session is None:
            return None
        if self._clock() > session.expires_at:
            self._media_session = None
            return None
        return session

    def clear_media_session(self) -> None:
        """Discard any active media candidate list."""
        self._media_session = None

    def _is_turn_media_active(self, turn: ConversationTurn) -> bool:
        if turn.monotonic_at is None:
            return True
        return (self._clock() - turn.monotonic_at) <= self._media_session_ttl_s

    def record_turn(
        self,
        raw_text: str,
        normalized_text: str,
        intent: str,
        entities: dict[str, Any] | None = None,
        result_message: str = "",
        success: bool = True,
        timestamp: str | None = None,
    ) -> ConversationTurn:
        """Append one turn to context memory (evicting the oldest beyond max_turns)."""
        turn = ConversationTurn(
            raw_text=raw_text,
            normalized_text=normalized_text,
            intent=intent,
            entities=dict(entities or {}),
            result_message=result_message,
            success=success,
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
            monotonic_at=self._clock(),
        )
        self._turns.append(turn)
        return turn

    def find_last_entity(self, key: str) -> tuple[ConversationTurn, Any] | None:
        """Find the most recent turn containing a non-empty entity value for key."""
        for turn in reversed(self._turns):
            val = turn.entities.get(key)
            if val is not None and str(val).strip():
                return turn, val
        return None

    def find_last_intent(self, intent_prefix: str) -> ConversationTurn | None:
        """Return the most recent turn whose intent starts with intent_prefix."""
        for turn in reversed(self._turns):
            if turn.intent.startswith(intent_prefix):
                return turn
        return None

    def _find_last_close_target(self) -> str | None:
        """Return the most recently opened app or media service name for 'close it'."""
        for turn in reversed(self._turns):
            app_val = turn.entities.get("app")
            if app_val is not None and str(app_val).strip():
                return str(app_val).strip()
            svc_val = turn.entities.get("service")
            if svc_val is not None and str(svc_val).strip():
                svc_clean = str(svc_val).strip().lower()
                if svc_clean == "youtube_music":
                    return "youtube music"
                if svc_clean == "youtube":
                    return "youtube"
            if turn.intent.startswith("media_play_youtube_music") or turn.intent.startswith("media_search_youtube_music"):
                return "youtube music"
            if turn.intent.startswith("media_play_youtube") or turn.intent.startswith("media_search_youtube"):
                return "youtube"
        return None

    def _find_recent_media_service(self) -> str | None:
        """Return 'youtube music' or 'youtube' when recently opened or searched in this session."""
        active_session = self.get_active_media_session()
        if active_session is not None:
            if active_session.service == "youtube_music":
                return "youtube music"
            if active_session.service == "youtube":
                return "youtube"
        for turn in reversed(self._turns):
            if not self._is_turn_media_active(turn):
                continue
            if "youtube_music" in turn.intent or turn.entities.get("service") == "youtube_music":
                return "youtube music"
            if "youtube" in turn.intent or turn.entities.get("service") == "youtube":
                return "youtube"
            if turn.intent == "system_open_app":
                app = str(turn.entities.get("app", "")).strip().lower()
                if "youtube music" in app:
                    return "youtube music"
                if "youtube" in app:
                    return "youtube"
        return None

    def resolve_followup(self, text: str) -> str:
        """Rewrite anaphoric follow-ups (e.g. 'open it again') using recent context."""
        cleaned = re.sub(r"[!?.\"]+$", "", text.strip())
        cleaned = clean_command_fillers_and_duplicates(re.sub(r"\s+", " ", cleaned).strip())
        if not cleaned or not self._turns:
            return text

        # Proactively prune expired media candidate sessions so stale sessions never intercept.
        active_media_session = self.get_active_media_session()
        last = self._turns[-1]
        is_media_context = (
            last.intent.startswith("media_") and self._is_turn_media_active(last)
        ) or active_media_session is not None

        if is_media_context:
            pause_hit = _MEDIA_PAUSE_FOLLOWUP_RE.match(cleaned)
            if pause_hit:
                return "stop media" if cleaned.lower().startswith("stop") else "pause media"
            if _MEDIA_NEXT_FOLLOWUP_RE.match(cleaned):
                return "next track"
            if _MEDIA_PREV_FOLLOWUP_RE.match(cleaned):
                return "previous track"
            if _MEDIA_RESUME_FOLLOWUP_RE.match(cleaned):
                return "resume media"
        else:
            pause_hit = _MEDIA_PAUSE_FOLLOWUP_RE.match(cleaned)
            if pause_hit:
                return "stop media" if cleaned.lower().startswith("stop") else "pause media"

        recent_media_svc = self._find_recent_media_service()
        if recent_media_svc and not _ALREADY_MEDIA_SVC_RE.search(cleaned):
            # Keep active session result picks ("play another one", "play the second one") routed directly.
            if not re.match(
                r"^(?:play\s+(?:the\s+)?(?:another|next|first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\s+(?:one|result)|play\s+result\s+\d+|another\s+one)$",
                cleaned,
                flags=re.IGNORECASE,
            ):
                play_q = _MEDIA_PLAY_QUERY_RE.match(cleaned)
                if play_q:
                    query = play_q.group("query").strip()
                    if query.lower() not in _GENERIC_MEDIA_WORDS:
                        return f"play {query} on {recent_media_svc}"
            immediate_svc: str | None = None
            if self._is_turn_media_active(last):
                if "youtube_music" in last.intent or last.entities.get("service") == "youtube_music":
                    immediate_svc = "youtube music"
                elif "youtube" in last.intent or last.entities.get("service") == "youtube":
                    immediate_svc = "youtube"
                elif last.intent == "system_open_app":
                    app_l = str(last.entities.get("app", "")).strip().lower()
                    if "youtube music" in app_l:
                        immediate_svc = "youtube music"
                    elif "youtube" in app_l:
                        immediate_svc = "youtube"
            if immediate_svc is not None:
                search_q = _MEDIA_SEARCH_QUERY_RE.match(cleaned)
                if search_q:
                    return f"search {search_q.group('query').strip()} on {immediate_svc}"

        if _OPEN_ANAPHORA_RE.match(cleaned):
            app_hit = self.find_last_entity("app")
            if app_hit is not None:
                return f"open {app_hit[1]}"

        if _CLOSE_ANAPHORA_RE.match(cleaned):
            close_target = self._find_last_close_target()
            if close_target is not None:
                return f"close {close_target}"

        if _BRIGHTER_RE.match(cleaned):
            return "brightness up"
        if _DIMMER_RE.match(cleaned):
            return "brightness down"

        if _LOUDER_RE.match(cleaned) or _TURN_UP_RE.match(cleaned):
            if last.intent == "system_brightness":
                return "brightness up"
            if is_media_context:
                return "media volume up"
            return "volume up"

        if _QUIETER_RE.match(cleaned) or _TURN_DOWN_RE.match(cleaned):
            if last.intent == "system_brightness":
                return "brightness down"
            if is_media_context:
                return "media volume down"
            return "volume down"

        weather_day = _WEATHER_DAY_RE.match(cleaned)
        if weather_day:
            weather_turn = self.find_last_intent("web_weather")
            if weather_turn is not None:
                day = weather_day.group("day").lower()
                location = str(weather_turn.entities.get("location", "")).strip()
                if location:
                    return f"weather in {location} {day}"
                return f"weather forecast {day}"

        return text
