"""3-tier NLU intent router: exact & regex rules -> RapidFuzz -> MiniLM similarity."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import threading
from typing import Any, Iterable

import numpy as np
from rapidfuzz import fuzz
import yaml

from kb.embeddings import (
    MiniLMSentenceEncoder as _MiniLMSentenceEncoder,
    SentenceEncoderBackend,
    find_local_hf_snapshot as _find_local_hf_snapshot,
    get_shared_minilm_encoder,
)
from nlu.corrector import DEFAULT_FILLER_WORDS, clean_command_fillers_and_duplicates

logger = logging.getLogger(__name__)

_DEFAULT_EXIT_PHRASES = ("bye", "bye bye", "bye-bye", "goodbye")
_DEFAULT_WAKE_SUFFIXES = (
    "swiby",
    "swee-bee",
    "sweeby",
    "swivy",
    "sweaty",
    "dooby",
    "doobie",
    "duby",
    "dubi",
)

_CORRECT_PREVIOUS_RE = re.compile(
    r"^\s*that was wrong[.,:\s]+i said\s+(.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
_LEARN_SPELLED_RE = re.compile(
    r"^\s*learn a new word[.,:\s]+spell it\s+(.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
_TELL_ME_ABOUT_RE = re.compile(
    r"^\s*tell me about\s+(?P<query>.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(?:why|how|when|where|did|do|does|was|were|would|could|should)\b",
    flags=re.IGNORECASE,
)
_NO_QUESTION_AUTO_INTENTS = frozenset({"security_lock", "knowledge_forget", "system_exit"})
_EXACT_ONLY_INTENTS = frozenset({"system_undo"})
_DRY_RUN_PIVOT_RE = re.compile(
    r"^(?P<prefix>.*?)\b(?P<cond>(?:if|f)\s+i)\s+(?P<verb>[a-z]+)\b[,:\s]+(?P<command>.+)$",
    flags=re.IGNORECASE,
)
_SHORT_DRY_RUN_PREFIXES = frozenset({"do", "would you do", "what do", "you do", "do you do"})
_DRY_RUN_VERBS = frozenset({"said", "say", "set"})


def _is_web_intent(intent: str) -> bool:
    """Return True for web_* intents that must always yield to system/local intents."""
    return intent.startswith("web_")

# Multi-word spoken letter phrases normalized before splitting single tokens.
_MULTIWORD_LETTERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdouble[\s-]+(?:u|you)\b", flags=re.IGNORECASE), "w"),
)

_SPOKEN_LETTER_MAP: dict[str, str] = {
    "a": "a",
    "ay": "a",
    "b": "b",
    "be": "b",
    "bee": "b",
    "c": "c",
    "see": "c",
    "sea": "c",
    "d": "d",
    "dee": "d",
    "e": "e",
    "ee": "e",
    "f": "f",
    "ef": "f",
    "eff": "f",
    "g": "g",
    "gee": "g",
    "h": "h",
    "aitch": "h",
    "i": "i",
    "eye": "i",
    "j": "j",
    "jay": "j",
    "k": "k",
    "kay": "k",
    "l": "l",
    "el": "l",
    "ell": "l",
    "m": "m",
    "em": "m",
    "n": "n",
    "en": "n",
    "o": "o",
    "oh": "o",
    "p": "p",
    "pee": "p",
    "q": "q",
    "cue": "q",
    "queue": "q",
    "r": "r",
    "are": "r",
    "s": "s",
    "es": "s",
    "ess": "s",
    "t": "t",
    "tea": "t",
    "tee": "t",
    "u": "u",
    "you": "u",
    "v": "v",
    "vee": "v",
    "w": "w",
    "x": "x",
    "ex": "x",
    "y": "y",
    "why": "y",
    "z": "z",
    "zee": "z",
    "zed": "z",
    "hyphen": "-",
    "dash": "-",
}


@dataclass(frozen=True)
class IntentMatch:
    """Matched NLU intent, parameters, confidence score, and clarification metadata."""

    intent: str
    params: dict[str, Any]
    confidence: float
    matched_by: str = "rule"
    needs_clarification: bool = False
    suggested_phrase: str | None = None
    missing_slot_prompt: str | None = None


_OPEN_ON_SERVICE_RE = re.compile(
    r"^(?P<before>.+?)\s+(?:on|in)\s+(?P<svc>youtube music|youtube|spotify)$",
    flags=re.IGNORECASE,
)
_TIMER_EXTRACT_RE = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?|(?:twenty|thirty|forty|fifty|sixty)[\s-]+(?:one|two|three|four|five|six|seven|eight|nine)|"
    r"a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty)\s*(?P<unit>hours?|hrs?|minutes?|mins?|seconds?|secs?)\b",
    flags=re.IGNORECASE,
)
_GENERIC_APP_PLACEHOLDERS = frozenset(
    {"", "it", "that", "this", "one", "app", "that app", "this app", "the app"}
)
_STATIC_CLARIFY_LABELS: dict[str, str] = {
    "system_exit": "exit Swiby",
    "system_time": "tell you the time",
    "system_status": "check system status",
    "system_screenshot": "take a screenshot",
    "system_undo": "undo the last action",
    "media_pause": "pause playback",
    "media_next": "skip to the next track",
    "media_previous": "go to the previous track",
    "media_volume": "adjust media volume",
    "media_play": "resume playback",
    "web_weather": "check the weather",
    "web_news": "read the latest news",
    "knowledge_list": "list what I remember",
    "productivity_note_list": "list your notes",
    "productivity_todo_list": "show your to-do list",
    "routine_list": "list routines",
    "security_lock": "lock the screen",
}


def _extract_service_and_query(norm: str, intent: str) -> tuple[str, str, str]:
    """Extract (service_key, service_label, cleaned_query) from ONLY user words."""
    if "youtube_music" in intent or "youtube music" in norm.lower():
        svc_key, svc_label = "youtube_music", "YouTube Music"
    elif "spotify" in intent or "spotify" in norm.lower():
        svc_key, svc_label = "spotify", "Spotify"
    else:
        svc_key, svc_label = "youtube", "YouTube"

    cleaned = re.sub(r"\s+", " ", norm.strip())
    # Strip leading service name + optional connector ("YouTube music and ...")
    cleaned = re.sub(
        r"^(?:youtube\s+music|youtube|spotify)\s*(?:,\s*)?(?:and|then)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip action verbs
    cleaned = re.sub(
        r"^(?:search(?:\s+for)?|find|look\s+up|play|put\s+on|open|show)(?:\s+for)?\b\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip trailing service destination
    cleaned = re.sub(
        r"\s+(?:on|in)\s+(?:youtube\s+music|youtube|spotify)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return svc_key, svc_label, cleaned.strip(" ,.")


def _build_safe_clarification(
    intent: str,
    user_text: str,
) -> tuple[str | None, dict[str, Any], str | None]:
    """Build (suggested_phrase, extracted_params, missing_slot_prompt) strictly from user words.

    Never echoes hardcoded YAML example slot values. Returns missing_slot_prompt when a
    mandatory parameter (such as app name, search query, or timer duration) is absent.
    """
    norm = re.sub(r"\s+", " ", user_text.strip())

    if intent == "productivity_timer":
        m_dur = _TIMER_EXTRACT_RE.search(norm)
        if m_dur:
            dur = f"{m_dur.group('num')} {m_dur.group('unit')}"
            return f"set a timer for {dur}", {"duration": dur}, None
        return None, {}, "For how long should I set the timer?"

    if intent == "productivity_reminder":
        m_rem = re.search(
            r"(?:remind me|reminder)(?: to)?\s+(?P<text>.+?)\s+in\s+(?P<dur>.+)$",
            norm,
            flags=re.IGNORECASE,
        )
        if m_rem:
            txt = m_rem.group("text").strip(" ,.")
            dur = m_rem.group("dur").strip(" ,.")
            if txt and dur:
                return f"remind you to {txt} in {dur}", {"text": txt, "duration": dur}, None
        return None, {}, "What should I remind you about and when?"

    if intent in {
        "media_search_youtube_music",
        "media_search_youtube",
        "media_search_spotify",
        "media_play_youtube_music",
        "media_play_youtube",
        "media_play_spotify",
    }:
        svc_key, svc_label, query = _extract_service_and_query(norm, intent)
        if not query or query.lower() in {"youtube", "youtube music", "spotify", "it", "that", "something"}:
            return None, {"service": svc_key}, f"What should I search for on {svc_label}?"
        verb = "play" if intent.startswith("media_play_") else "search for"
        return f"{verb} {query} on {svc_label}", {"query": query, "service": svc_key}, None

    if intent == "media_play":
        m_play = re.match(r"^(?:play|put on)\s+(?P<q>.+)$", norm, flags=re.IGNORECASE)
        if m_play:
            q = m_play.group("q").strip(" ,.")
            if q.lower() in {"music", "audio", "playback", "media"}:
                return "resume playback", {}, None
            if q.lower() in {"a song", "the song", "something", "it", "that"}:
                return None, {}, "Which song or artist?"
            if q:
                return f"play {q}", {"query": q}, None
        return "resume playback", {}, None

    if intent == "media_close":
        low = norm.lower()
        if "youtube music" in low:
            return "close the YouTube Music window", {"service": "youtube_music"}, None
        if "youtube" in low:
            return "close the YouTube window", {"service": "youtube"}, None
        return "close the media window", {}, None

    if intent in {"system_open_app", "system_close_app"}:
        verb = "open" if intent == "system_open_app" else "close"
        m_app = re.match(
            r"^(?:open|launch|start|close|quit)\s+(?P<app>.+)$",
            norm,
            flags=re.IGNORECASE,
        )
        candidate_app = m_app.group("app").strip(" ,.") if m_app else ""
        if not candidate_app or candidate_app.lower() in _GENERIC_APP_PLACEHOLDERS:
            return None, {}, "Which app do you mean?"
        return f"{verb} {candidate_app}", {"app": candidate_app}, None

    if intent == "system_file_search":
        q = re.sub(
            r"^(?:find|search(?: for)?|locate)(?:\s+the)?(?:\s+files?(?:\s+(?:named|matching|called))?)?\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip(" .?")
        if not q:
            return None, {}, "What file should I search for?"
        return f"find file {q}", {"query": q}, None

    if intent == "web_weather":
        params: dict[str, Any] = {}
        day = "tomorrow" if "tomorrow" in norm.lower() else ("today" if "today" in norm.lower() else "")
        if day:
            params["day"] = day
        m_city = re.search(r"\b(?:in|for|at)\s+(?P<loc>[A-Za-z][A-Za-z\s'-]{1,40})$", norm, flags=re.IGNORECASE)
        if m_city:
            loc = re.sub(r"\b(?:today|tomorrow)\b", "", m_city.group("loc"), flags=re.IGNORECASE).strip()
            if loc:
                params["location"] = loc
                suffix = f" {day}" if day else ""
                return f"check the weather in {loc}{suffix}", params, None
        suffix = f" {day}" if day else ""
        return f"check the weather{suffix}", params, None

    if intent in {"web_search", "web_wikipedia"}:
        q = re.sub(
            r"^(?:wikipedia(?:\s+summary(?:\s+of)?)?|who\s+is|what\s+is|search(?:\s+for)?|look\s+up|find)\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip(" ?.")
        if not q:
            return None, {}, "What would you like me to look up?"
        param_key = "topic" if intent == "web_wikipedia" else "query"
        prefix = "look up" if intent == "web_wikipedia" else "search for"
        return f"{prefix} {q}", {param_key: q}, None

    if intent in {"web_explain", "web_research", "web_pros_cons", "web_fact_check"}:
        cleaned_topic = re.sub(
            r"^(?:explain(?:ed)?|research|gather\s+(?:sources|information|research|excerpts)\s+(?:on|about)|"
            r"fact[\s-]?check|check\s+the\s+claim|pros\s+and\s+cons\s+of|advantages\s+and\s+disadvantages\s+of)\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip(" ?.")
        if not cleaned_topic:
            return None, {}, "What topic would you like me to check?"
        param_key = "claim" if intent == "web_fact_check" else "topic"
        verb_label = intent.replace("web_", "").replace("_", " ")
        return f"{verb_label} {cleaned_topic}", {param_key: cleaned_topic}, None

    if intent == "web_compare":
        m_cmp = re.match(
            r"^(?:compare|difference between)\s+(?P<a>.+?)\s+(?:and|vs\.?|versus|with|to)\s+(?P<b>.+)$",
            norm,
            flags=re.IGNORECASE,
        )
        if m_cmp:
            a = m_cmp.group("a").strip(" ?.")
            b = m_cmp.group("b").strip(" ?.")
            if a and b:
                return f"compare {a} and {b}", {"subject_a": a, "subject_b": b}, None
        return None, {}, "Which two subjects should I compare?"

    if intent == "web_set_preference":
        m_city = re.search(r"\bcity(?:\s+to)?\s+(?P<city>[A-Za-z][A-Za-z\s'-]{1,40})$", norm, flags=re.IGNORECASE)
        if m_city:
            city = m_city.group("city").strip()
            return f"set your default city to {city}", {"city": city}, None
        return None, {}, "Which city should I set as your default?"

    if intent == "productivity_note":
        txt = re.sub(
            r"^(?:take a note|note that|save note|write down|add a note|create a note)[:,\s]*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip()
        if not txt:
            return None, {}, "What should I write in the note?"
        return f"take a note: {txt}", {"text": txt}, None

    if intent == "productivity_todo_add":
        txt = re.sub(
            r"^(?:add|put)\s+(.+?)(?:\s+to (?:my )?(?:todo|to-do) list)?$",
            r"\1",
            norm,
            flags=re.IGNORECASE,
        ).strip()
        if not txt or txt.lower() in {"todo", "to-do", "task", "something"}:
            return None, {}, "What task should I add?"
        return f"add {txt} to your to-do list", {"task": txt}, None

    if intent == "productivity_todo_done":
        txt = re.sub(
            r"^(?:complete|finish|mark done|check off|mark)\s+(?:task\s+|todo\s+)?",
            "",
            norm,
            flags=re.IGNORECASE,
        )
        txt = re.sub(r"\s+(?:as\s+)?(?:done|completed?)$", "", txt, flags=re.IGNORECASE).strip(" .")
        if not txt:
            return None, {}, "Which task should I mark as done?"
        return f"mark {txt} as done", {"target": txt}, None

    if intent == "knowledge_remember":
        fact = re.sub(
            r"^(?:remember(?:\s+that)?|keep\s+in\s+mind(?:\s+that)?)\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip(" .")
        if not fact:
            return None, {}, "What should I remember?"
        return f"remember {fact}", {"fact": fact}, None

    if intent in {"knowledge_note_search", "knowledge_query"}:
        q = re.sub(
            r"^(?:what did i (?:note|write|save)(?:\s+down)?\s+(?:about|for)|"
            r"(?:what do |do )?you know about|"
            r"(?:search|find|check|query)\s+(?:my\s+)?(?:notes|knowledge(?:\s+base)?)(?:\s+(?:for|about))?)\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip(" ?.")
        if not q:
            return None, {}, "What topic should I search your notes for?"
        return f"search your notes for {q}", {"query": q}, None

    if intent == "knowledge_forget":
        if norm.lower().strip() == "forget that":
            return "forget that", {}, None
        target = re.sub(
            r"^(?:forget|forgot|delete remembered fact)(?:\s+that)?\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        ).strip(" .")
        if not target:
            return None, {}, "What should I forget?"
        return f"forget {target}", {"target": target}, None

    if intent == "media_volume":
        m_lvl = re.search(r"\b(\d{1,3})\b", norm)
        if m_lvl:
            lvl = m_lvl.group(1)
            return f"set media volume to {lvl}", {"level": lvl}, None
        if "down" in norm.lower() or "lower" in norm.lower() or "decrease" in norm.lower():
            return "turn media volume down", {"direction": "down"}, None
        if "up" in norm.lower() or "raise" in norm.lower() or "increase" in norm.lower():
            return "turn media volume up", {"direction": "up"}, None
        if "mute" in norm.lower():
            act = "unmute" if "unmute" in norm.lower() else "mute"
            return f"{act} media", {"action": act}, None
        return "adjust media volume", {}, None

    if intent == "system_volume":
        m_lvl = re.search(r"\b(\d{1,3})\b", norm)
        if m_lvl:
            lvl = m_lvl.group(1)
            return f"set volume to {lvl}", {"level": lvl}, None
        if "down" in norm.lower() or "lower" in norm.lower() or "decrease" in norm.lower():
            return "turn volume down", {"direction": "down"}, None
        if "up" in norm.lower() or "raise" in norm.lower() or "increase" in norm.lower():
            return "turn volume up", {"direction": "up"}, None
        if "mute" in norm.lower():
            act = "unmute" if "unmute" in norm.lower() else "mute"
            return f"{act} the volume", {"action": act}, None
        return "adjust the volume", {}, None

    if intent == "system_brightness":
        m_lvl = re.search(r"\b(\d{1,3})\b", norm)
        if m_lvl:
            lvl = m_lvl.group(1)
            return f"set brightness to {lvl}", {"level": lvl}, None
        if any(w in norm.lower() for w in ("down", "lower", "decrease", "dim")):
            return "turn brightness down", {"direction": "down"}, None
        if any(w in norm.lower() for w in ("up", "raise", "increase")):
            return "turn brightness up", {"direction": "up"}, None
        return "adjust screen brightness", {}, None

    if intent == "knowledge_index_documents":
        for folder in ("documents", "desktop", "downloads", "files"):
            if folder in norm.lower():
                return f"index your {folder} folder", {"folder": folder}, None
        return "index your documents folder", {"folder": "documents"}, None

    if intent == "routine_run":
        m_rt = re.search(
            r"(?:run|start|activate|enable)\s+(?:the\s+)?(?P<routine>.+?)(?:\s+routine)?$",
            norm,
            flags=re.IGNORECASE,
        )
        if m_rt and m_rt.group("routine").strip():
            r_name = m_rt.group("routine").strip()
            return f"run the {r_name} routine", {"routine": r_name}, None
        return None, {}, "Which routine should I run?"

    if intent == "plan_dry_run":
        m_dr = re.search(r"(?:dry run|if i said)\s+(?P<cmd>.+)$", norm, flags=re.IGNORECASE)
        if m_dr and m_dr.group("cmd").strip():
            cmd = m_dr.group("cmd").strip()
            return f"dry run {cmd}", {"command": cmd}, None
        return None, {}, "What command would you like me to preview?"

    if intent in _STATIC_CLARIFY_LABELS:
        return _STATIC_CLARIFY_LABELS[intent], {}, None

    # Fallback: human-readable intent label without exposing unrelated YAML examples.
    readable = intent.replace("_", " ").strip()
    return readable, {}, None


@dataclass(frozen=True)
class _ExampleEntry:
    """Flattened YAML example phrase linked to its parent intent."""

    intent: str
    phrase: str


@dataclass(frozen=True)
class _RegexRule:
    """Compiled regex pattern linked to its parent intent."""

    intent: str
    pattern: re.Pattern[str]


def _normalize_for_match(
    text: str,
    filler_words: Iterable[str] = DEFAULT_FILLER_WORDS,
) -> str:
    """Strip fillers, duplicate words, outer sentence punctuation, and collapse whitespace."""
    cleaned = re.sub(r"[!?.\"]+$", "", text.strip())
    cleaned = clean_command_fillers_and_duplicates(cleaned, filler_words)
    return re.sub(r"\s+", " ", cleaned).strip()


def _match_fuzzy_dry_run(norm: str) -> IntentMatch | None:
    """Match noisy dry-run queries only when 'if i said/say/set' (or close) is present."""
    hit = _DRY_RUN_PIVOT_RE.match(norm)
    if not hit:
        return None
    verb = hit.group("verb").strip().lower()
    if verb not in _DRY_RUN_VERBS and fuzz.ratio(verb, "said") < 70.0:
        return None
    cmd = hit.group("command").strip()
    if not cmd:
        return None
    prefix_norm = re.sub(r"[^a-z\s]", " ", hit.group("prefix").lower())
    prefix_norm = re.sub(r"\s+", " ", prefix_norm).strip()
    if prefix_norm in _SHORT_DRY_RUN_PREFIXES:
        return IntentMatch(
            intent="plan_dry_run",
            params={"command": cmd},
            confidence=0.90,
            matched_by="regex",
        )
    if fuzz.ratio(f"{prefix_norm} if i said".strip(), "what would you do if i said") >= 70.0:
        return IntentMatch(
            intent="plan_dry_run",
            params={"command": cmd},
            confidence=0.90,
            matched_by="regex",
        )
    return None


def parse_spelled_word(spoken_letters: str) -> str:
    """Build a canonical word from spoken letters (e.g., 's w i b y' -> 'swiby')."""
    text = spoken_letters.strip()
    if not text:
        raise ValueError("No letters provided to spell the word.")

    for pattern, letter in _MULTIWORD_LETTERS:
        text = pattern.sub(letter, text)

    tokens = [tok for tok in re.split(r"[\s,.\-]+", text) if tok]
    if not tokens:
        raise ValueError("No letters provided to spell the word.")

    if len(tokens) == 1 and tokens[0].lower() not in _SPOKEN_LETTER_MAP:
        cleaned = re.sub(r"[^A-Za-z0-9]", "", tokens[0]).lower()
        if not cleaned:
            raise ValueError("Could not parse any letters from spelled input.")
        return cleaned

    chars: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower in _SPOKEN_LETTER_MAP:
            chars.append(_SPOKEN_LETTER_MAP[lower])
        elif len(lower) == 1 and lower.isalnum():
            chars.append(lower)
        elif lower.isalpha():
            chars.append(lower)
        else:
            raise ValueError(f"Unrecognized spelled token: '{tok}'")

    word = "".join(chars).strip("-")
    if not word:
        raise ValueError("Could not build a valid word from spoken letters.")
    return word


class IntentRouter:
    """Routes transcripts through exact/regex rules -> RapidFuzz -> MiniLM similarity."""

    def __init__(
        self,
        intents_path: Path | None = None,
        rapidfuzz_threshold: float = 0.82,
        rapidfuzz_low_threshold: float = 0.65,
        semantic_threshold: float = 0.62,
        low_confidence_threshold: float = 0.40,
        exit_phrases: Iterable[str] = _DEFAULT_EXIT_PHRASES,
        wake_variants: Iterable[str] = _DEFAULT_WAKE_SUFFIXES,
        filler_words: Iterable[str] = DEFAULT_FILLER_WORDS,
        known_apps: Iterable[str] = (),
        encoder: SentenceEncoderBackend | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Path | None = None,
        enable_semantic: bool = True,
        eager_semantic: bool | None = None,
    ) -> None:
        self._rapidfuzz_threshold = rapidfuzz_threshold
        self._rapidfuzz_low_threshold = rapidfuzz_low_threshold
        self._semantic_threshold = semantic_threshold
        self._low_confidence_threshold = low_confidence_threshold
        self._exit_phrases = {
            phrase.strip().lower() for phrase in exit_phrases if phrase.strip()
        }
        self._wake_suffixes = sorted(
            {variant.strip().lower() for variant in wake_variants if variant.strip()},
            key=len,
            reverse=True,
        )
        self._filler_words = tuple(
            str(w).strip().lower() for w in filler_words if str(w).strip()
        )
        self._known_apps: set[str] = {
            str(a).strip().lower() for a in known_apps if str(a).strip()
        }
        if intents_path is not None:
            allowlist_candidate = intents_path.resolve().parent / "allowlist.yaml"
            if allowlist_candidate.is_file():
                try:
                    with allowlist_candidate.open("r", encoding="utf-8") as ah:
                        al_raw = yaml.safe_load(ah) or {}
                    apps_map = al_raw.get("apps") if isinstance(al_raw, dict) else None
                    if isinstance(apps_map, dict):
                        for app_key, spec in apps_map.items():
                            k_clean = str(app_key).strip().lower()
                            if k_clean:
                                self._known_apps.add(k_clean)
                            if isinstance(spec, dict):
                                for alias in spec.get("aliases") or ():
                                    a_clean = str(alias).strip().lower()
                                    if a_clean:
                                        self._known_apps.add(a_clean)
                except Exception:
                    pass
        self._known_apps.update({"youtube", "youtube music", "spotify", "pycharm"})
        self._encoder: SentenceEncoderBackend | None = encoder
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._enable_semantic = enable_semantic
        self._eager_semantic = (
            (encoder is not None) if eager_semantic is None else eager_semantic
        )
        self._semantic_lock = threading.Lock()

        self._exact_map: dict[str, str] = {}
        self._regex_rules: list[_RegexRule] = []
        self._examples: list[_ExampleEntry] = []
        self._example_embeddings: np.ndarray | None = None

        if intents_path is not None:
            self.load_intents(intents_path)

    def load_intents(self, intents_path: Path) -> None:
        """Load exact phrases, regex patterns, and example phrases from YAML."""
        resolved = intents_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Intents file not found: {resolved}")

        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        intents_raw = raw.get("intents")
        if not isinstance(intents_raw, dict):
            raise ValueError(f"Missing or invalid 'intents' mapping in {resolved}")

        self._exact_map = {}
        self._regex_rules = []
        self._examples = []
        self._example_embeddings = None

        for intent_name, spec in intents_raw.items():
            if not isinstance(spec, dict):
                continue
            name = str(intent_name).strip()
            for phrase in spec.get("exact") or []:
                norm = _normalize_for_match(str(phrase)).lower()
                if norm:
                    self._exact_map[norm] = name
                    self._examples.append(_ExampleEntry(intent=name, phrase=str(phrase).strip()))

            for pattern_str in spec.get("patterns") or []:
                compiled = re.compile(str(pattern_str), flags=re.IGNORECASE)
                self._regex_rules.append(_RegexRule(intent=name, pattern=compiled))

            for example in spec.get("examples") or []:
                clean_ex = str(example).strip()
                if clean_ex:
                    self._examples.append(_ExampleEntry(intent=name, phrase=clean_ex))

        if self._enable_semantic and self._examples and self._eager_semantic:
            self._build_example_embeddings()

    def set_known_apps(self, app_aliases: Iterable[str]) -> None:
        """Register allowlisted desktop app names/aliases for narrow open-app routing."""
        for alias in app_aliases:
            clean = str(alias).strip().lower()
            if clean:
                self._known_apps.add(clean)

    def warmup_semantic(self) -> None:
        """Lazily load MiniLM and precompute intent example embeddings."""
        if not self._enable_semantic or not self._examples:
            return
        if self._example_embeddings is not None:
            return
        self._build_example_embeddings()

    def _get_encoder(self) -> SentenceEncoderBackend | None:
        if not self._enable_semantic:
            return None
        if self._encoder is None:
            try:
                self._encoder = get_shared_minilm_encoder(
                    self._model_name, cache_dir=self._cache_dir
                )
            except Exception as exc:
                logger.warning("MiniLM encoder unavailable (%s); semantic routing disabled.", exc)
                self._enable_semantic = False
                return None
        return self._encoder

    def _build_example_embeddings(self) -> None:
        with self._semantic_lock:
            if self._example_embeddings is not None or not self._examples:
                return
            encoder = self._get_encoder()
            if encoder is None:
                return
            phrases = [entry.phrase for entry in self._examples]
            vecs = np.asarray(encoder.encode(phrases), dtype=np.float32)
            if vecs.ndim == 2 and vecs.shape[0] == len(phrases):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms > 0.0, norms, 1.0)
                self._example_embeddings = vecs / norms

    def _is_exit_phrase(self, text: str) -> bool:
        """Return True when the utterance is an exact exit command (with optional wake suffix)."""
        normalized = re.sub(r"[,!?.\"\']+", " ", text).strip().lower()
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized:
            return False
        if normalized in self._exit_phrases:
            return True
        for suffix in self._wake_suffixes:
            suffix_clean = re.sub(r"\s+", " ", suffix.replace("-", " ").strip())
            for candidate_suffix in (suffix, suffix_clean):
                if normalized.endswith(f" {candidate_suffix}"):
                    stem = normalized[: -len(candidate_suffix)].strip()
                    if stem in self._exit_phrases:
                        return True
        return False

    def _match_rules(self, cleaned: str, *, include_web: bool = True) -> IntentMatch | None:
        """Tier 1: built-in commands, YAML exact phrases, and YAML regex patterns.

        Non-web intents are checked before web intents so system commands take priority.
        """
        if self._is_exit_phrase(cleaned):
            return IntentMatch(
                intent="system_exit",
                params={},
                confidence=1.0,
                matched_by="exact",
            )

        correct_match = _CORRECT_PREVIOUS_RE.match(cleaned)
        if correct_match:
            canonical = correct_match.group(1).strip().strip(".,!?\"'")
            if canonical:
                return IntentMatch(
                    intent="vocab_correct_previous",
                    params={"canonical": canonical},
                    confidence=1.0,
                    matched_by="regex",
                )

        spell_match = _LEARN_SPELLED_RE.match(cleaned)
        if spell_match:
            return IntentMatch(
                intent="vocab_learn_spelled_word",
                params={"spoken_letters": spell_match.group(1).strip()},
                confidence=1.0,
                matched_by="regex",
            )

        norm = _normalize_for_match(cleaned, self._filler_words)
        norm_lower = norm.lower()
        if norm_lower in self._exact_map:
            intent_name = self._exact_map[norm_lower]
            if include_web or not _is_web_intent(intent_name):
                return IntentMatch(
                    intent=intent_name,
                    params={},
                    confidence=1.0,
                    matched_by="exact",
                    suggested_phrase=norm,
                )

        for web_pass in ((False, True) if include_web else (False,)):
            for rule in self._regex_rules:
                if _is_web_intent(rule.intent) is not web_pass:
                    continue
                regex_hit = rule.pattern.match(norm)
                if regex_hit:
                    params = {
                        k: v.strip() for k, v in regex_hit.groupdict().items() if v is not None
                    }
                    if rule.intent == "system_open_app":
                        app_cand = params.get("app", "").strip()
                        on_svc = _OPEN_ON_SERVICE_RE.match(app_cand)
                        if on_svc:
                            before_on = on_svc.group("before").strip().lower()
                            # Condition 2: narrow exclusion — skip system_open_app only when
                            # the phrase before "on" is NOT a known allowlisted app.
                            if before_on not in self._known_apps:
                                continue
                    return IntentMatch(
                        intent=rule.intent,
                        params=params,
                        confidence=0.95,
                        matched_by="regex",
                    )

        dry_hit = _match_fuzzy_dry_run(norm)
        if dry_hit is not None:
            return dry_hit

        return None

    def _best_rapidfuzz(
        self, norm_lower: str, *, include_web: bool = True
    ) -> tuple[str, str, float] | None:
        """Tier 2: best RapidFuzz similarity across YAML exact and example phrases."""
        if not self._examples:
            return None
        best_intent = ""
        best_phrase = ""
        best_score = -1.0
        for entry in self._examples:
            if entry.intent in _EXACT_ONLY_INTENTS:
                continue
            if not include_web and _is_web_intent(entry.intent):
                continue
            score = fuzz.token_sort_ratio(norm_lower, entry.phrase.lower()) / 100.0
            if score > best_score:
                best_score = score
                best_intent = entry.intent
                best_phrase = entry.phrase
        return (best_intent, best_phrase, best_score) if best_score >= 0.0 else None

    def _best_semantic(
        self, norm: str, *, include_web: bool = True
    ) -> tuple[str, str, float] | None:
        """Tier 3: cosine similarity using MiniLM embeddings against YAML examples."""
        if not self._enable_semantic:
            return None
        if self._example_embeddings is None:
            self.warmup_semantic()
        if self._example_embeddings is None:
            return None
        encoder = self._get_encoder()
        if encoder is None:
            return None

        query_vec = np.asarray(encoder.encode([norm]), dtype=np.float32)
        if query_vec.ndim != 2 or query_vec.shape[0] == 0:
            return None
        q = query_vec[0]
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0.0:
            return None
        q = q / q_norm

        sims = self._example_embeddings @ q
        best_idx = -1
        best_sim = -1.0
        for idx, entry in enumerate(self._examples):
            if entry.intent in _EXACT_ONLY_INTENTS:
                continue
            if not include_web and _is_web_intent(entry.intent):
                continue
            val = float(sims[idx])
            if val > best_sim:
                best_sim = val
                best_idx = idx
        if best_idx < 0:
            return None
        score = float(max(0.0, min(1.0, best_sim)))
        entry = self._examples[best_idx]
        return entry.intent, entry.phrase, score

    def match(self, transcript: str) -> IntentMatch | None:
        """Match transcript via Rules -> RapidFuzz -> MiniLM, with Did-you-mean fallback."""
        cleaned = transcript.strip()
        if not cleaned:
            return None

        norm = _normalize_for_match(cleaned, self._filler_words)
        norm_lower = norm.lower()

        # Priority guard: "Tell me about X" always yields to any confident non-web intent.
        # Check Rules (norm, subject) -> RapidFuzz (subject, norm) -> MiniLM (subject, norm).
        tell_hit = _TELL_ME_ABOUT_RE.match(norm)
        if tell_hit:
            subject = tell_hit.group("query").strip()
            for candidate in (norm, subject):
                rule_sys = self._match_rules(candidate, include_web=False)
                if rule_sys is not None:
                    return rule_sys
            for candidate in (subject, norm):
                cand_norm = _normalize_for_match(candidate)
                rf_sys = self._best_rapidfuzz(cand_norm.lower(), include_web=False)
                if rf_sys is not None and rf_sys[2] >= self._rapidfuzz_threshold:
                    safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(
                        rf_sys[0], cand_norm
                    )
                    if missing_prompt:
                        return IntentMatch(
                            intent=rf_sys[0],
                            params=extracted_params,
                            confidence=rf_sys[2],
                            matched_by="rapidfuzz",
                            needs_clarification=True,
                            suggested_phrase=None,
                            missing_slot_prompt=missing_prompt,
                        )
                    return IntentMatch(
                        intent=rf_sys[0],
                        params=extracted_params,
                        confidence=rf_sys[2],
                        matched_by="rapidfuzz",
                        suggested_phrase=safe_phrase,
                    )
            for candidate in (subject, norm):
                cand_norm = _normalize_for_match(candidate)
                sem_sys = self._best_semantic(cand_norm, include_web=False)
                if sem_sys is not None and sem_sys[2] >= self._semantic_threshold:
                    safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(
                        sem_sys[0], cand_norm
                    )
                    if missing_prompt:
                        return IntentMatch(
                            intent=sem_sys[0],
                            params=extracted_params,
                            confidence=sem_sys[2],
                            matched_by="minilm",
                            needs_clarification=True,
                            suggested_phrase=None,
                            missing_slot_prompt=missing_prompt,
                        )
                    return IntentMatch(
                        intent=sem_sys[0],
                        params=extracted_params,
                        confidence=sem_sys[2],
                        matched_by="minilm",
                        suggested_phrase=safe_phrase,
                    )
            return IntentMatch(
                intent="web_search",
                params={"query": subject},
                confidence=0.80,
                matched_by="regex",
            )

        # Tier 1: Exact & regex rules (non-web checked before web)
        rule_hit = self._match_rules(cleaned, include_web=True)
        if rule_hit is not None:
            return rule_hit

        if not self._examples:
            return None

        # Tier 2: RapidFuzz (non-web priority over web)
        is_question = bool(_QUESTION_PREFIX_RE.match(norm))
        rf_sys = self._best_rapidfuzz(norm_lower, include_web=False)
        if (
            rf_sys is not None
            and rf_sys[2] >= self._rapidfuzz_threshold
            and not (is_question and rf_sys[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(rf_sys[0], norm)
            if missing_prompt:
                return IntentMatch(
                    intent=rf_sys[0],
                    params=extracted_params,
                    confidence=rf_sys[2],
                    matched_by="rapidfuzz",
                    needs_clarification=True,
                    suggested_phrase=None,
                    missing_slot_prompt=missing_prompt,
                )
            return IntentMatch(
                intent=rf_sys[0],
                params=extracted_params,
                confidence=rf_sys[2],
                matched_by="rapidfuzz",
                suggested_phrase=safe_phrase,
            )
        rf_best = self._best_rapidfuzz(norm_lower, include_web=True)
        if (
            rf_best is not None
            and rf_best[2] >= self._rapidfuzz_threshold
            and not (is_question and rf_best[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(rf_best[0], norm)
            if missing_prompt:
                return IntentMatch(
                    intent=rf_best[0],
                    params=extracted_params,
                    confidence=rf_best[2],
                    matched_by="rapidfuzz",
                    needs_clarification=True,
                    suggested_phrase=None,
                    missing_slot_prompt=missing_prompt,
                )
            return IntentMatch(
                intent=rf_best[0],
                params=extracted_params,
                confidence=rf_best[2],
                matched_by="rapidfuzz",
                suggested_phrase=safe_phrase,
            )

        # Tier 3: MiniLM embedding similarity (non-web priority over web)
        sem_sys = self._best_semantic(norm, include_web=False)
        if (
            sem_sys is not None
            and sem_sys[2] >= self._semantic_threshold
            and not (is_question and sem_sys[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(sem_sys[0], norm)
            if missing_prompt:
                return IntentMatch(
                    intent=sem_sys[0],
                    params=extracted_params,
                    confidence=sem_sys[2],
                    matched_by="minilm",
                    needs_clarification=True,
                    suggested_phrase=None,
                    missing_slot_prompt=missing_prompt,
                )
            return IntentMatch(
                intent=sem_sys[0],
                params=extracted_params,
                confidence=sem_sys[2],
                matched_by="minilm",
                suggested_phrase=safe_phrase,
            )
        sem_best = self._best_semantic(norm, include_web=True)
        if (
            sem_best is not None
            and sem_best[2] >= self._semantic_threshold
            and not (is_question and sem_best[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(sem_best[0], norm)
            if missing_prompt:
                return IntentMatch(
                    intent=sem_best[0],
                    params=extracted_params,
                    confidence=sem_best[2],
                    matched_by="minilm",
                    needs_clarification=True,
                    suggested_phrase=None,
                    missing_slot_prompt=missing_prompt,
                )
            return IntentMatch(
                intent=sem_best[0],
                params=extracted_params,
                confidence=sem_best[2],
                matched_by="minilm",
                suggested_phrase=safe_phrase,
            )

        # Low-confidence clarification ("Did you mean X?") built solely from user's extracted slots.
        clarify_candidates: list[tuple[str, str, float, str]] = []
        for cand, method, thresh in (
            (sem_sys, "minilm", self._low_confidence_threshold),
            (rf_sys, "rapidfuzz", self._rapidfuzz_low_threshold),
            (sem_best, "minilm", self._low_confidence_threshold),
            (rf_best, "rapidfuzz", self._rapidfuzz_low_threshold),
        ):
            if (
                cand is not None
                and cand[2] >= thresh
                and not (is_question and cand[0] in _NO_QUESTION_AUTO_INTENTS)
            ):
                clarify_candidates.append((cand[0], cand[1], cand[2], method))

        if clarify_candidates:
            non_web = [c for c in clarify_candidates if not _is_web_intent(c[0])]
            pool = non_web if non_web else clarify_candidates
            best_intent, _best_example, best_score, best_method = max(
                pool, key=lambda item: item[2]
            )
            safe_phrase, extracted_params, missing_prompt = _build_safe_clarification(best_intent, norm)
            return IntentMatch(
                intent=best_intent,
                params=extracted_params,
                confidence=best_score,
                matched_by=best_method,
                needs_clarification=True,
                suggested_phrase=safe_phrase,
                missing_slot_prompt=missing_prompt,
            )

        return None
