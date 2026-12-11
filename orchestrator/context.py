"""Short-term rolling conversation context memory and follow-up resolution."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any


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


_OPEN_ANAPHORA_RE = re.compile(
    r"^(?:open|launch|start|reopen)\s+(?:it|that)(?:\s+again)?$",
    flags=re.IGNORECASE,
)
_CLOSE_ANAPHORA_RE = re.compile(
    r"^(?:close|quit|stop)\s+(?:it|that)$",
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


class ContextMemory:
    """Sliding window of the last N turns used to resolve anaphoric follow-ups."""

    def __init__(self, max_turns: int = 10) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1.")
        self._max_turns = max_turns
        self._turns: deque[ConversationTurn] = deque(maxlen=max_turns)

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
        """Clear all remembered turns."""
        self._turns.clear()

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

    def resolve_followup(self, text: str) -> str:
        """Rewrite anaphoric follow-ups (e.g. 'open it again') using recent context."""
        cleaned = re.sub(r"[!?.\"]+$", "", text.strip())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned or not self._turns:
            return text

        if _OPEN_ANAPHORA_RE.match(cleaned):
            app_hit = self.find_last_entity("app")
            if app_hit is not None:
                return f"open {app_hit[1]}"

        if _CLOSE_ANAPHORA_RE.match(cleaned):
            app_hit = self.find_last_entity("app")
            if app_hit is not None:
                return f"close {app_hit[1]}"

        last = self._turns[-1]
        if _BRIGHTER_RE.match(cleaned):
            return "brightness up"
        if _DIMMER_RE.match(cleaned):
            return "brightness down"

        if _LOUDER_RE.match(cleaned) or _TURN_UP_RE.match(cleaned):
            if last.intent == "system_brightness":
                return "brightness up"
            return "volume up"

        if _QUIETER_RE.match(cleaned) or _TURN_DOWN_RE.match(cleaned):
            if last.intent == "system_brightness":
                return "brightness down"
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
