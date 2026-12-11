"""Unit tests for 20 sample commands across Rules -> RapidFuzz -> MiniLM + clarification."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from core.config import NluConfig, load_config
from core.stt import TranscriptionResult
from kb.store import KnowledgeBase
from main import SessionState, _emit_and_speak
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentRouter


class _FakeMiniLMEncoder:
    """Deterministic concept-space encoder simulating MiniLM semantic similarity."""

    _AXES: tuple[tuple[str, ...], ...] = (
        ("bye", "goodbye", "exit", "shut"),
        ("time", "date", "clock"),
        ("computer", "cpu", "memory", "battery", "charged", "laptop", "status"),
        ("open", "launch", "notepad", "calculator", "browser"),
        ("weather", "rain", "umbrella", "temperature", "outside", "forecast"),
        ("search", "wikipedia", "information", "look"),
        ("timer", "countdown", "remind", "minutes"),
        ("note", "notes", "reminder", "scratchpad", "wrote", "save", "saved"),
        ("music", "song", "track", "play", "playing", "audio", "playback", "relaxing"),
        ("pause", "stop", "silence"),
        ("lock", "locked", "secure", "workstation", "desktop", "screen"),
        ("volume", "mute", "unmute", "speakers"),
        ("brightness", "dim", "display", "monitor"),
        ("screenshot", "snapshot", "capture"),
        (),  # Orthogonal filler axis for controlled low-confidence testing
    )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for text in texts:
            words = set(text.lower().replace("'", " ").split())
            vec = np.zeros(len(self._AXES), dtype=np.float32)
            for idx, axis_words in enumerate(self._AXES):
                overlap = len(words.intersection(axis_words))
                if overlap:
                    vec[idx] = float(overlap)
            if "ambiguous_temp" in words:
                # Produces moderate similarity (~0.50) to weather axis to trigger clarification.
                vec = np.zeros(len(self._AXES), dtype=np.float32)
                vec[4] = 0.50
                vec[-1] = 0.866
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            rows.append(vec)
        return np.stack(rows, axis=0)


def _build_router() -> IntentRouter:
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    return IntentRouter(
        intents_path=intents_path,
        rapidfuzz_threshold=0.82,
        semantic_threshold=0.62,
        low_confidence_threshold=0.40,
        encoder=_FakeMiniLMEncoder(),
    )


@pytest.mark.parametrize(
    ("command", "expected_intent", "expected_tier", "expected_clarify"),
    [
        # --- Tier 1: Exact phrases (5) ---
        ("bye", "system_exit", "exact", False),
        ("what time is it", "system_time", "exact", False),
        ("system status", "system_status", "exact", False),
        ("weather", "web_weather", "exact", False),
        ("lock screen", "security_lock", "exact", False),
        # --- Tier 1: Regex rules (5) ---
        ("open notepad", "system_open_app", "regex", False),
        ("weather in Tokyo", "web_weather", "regex", False),
        ("search for python asyncio", "web_search", "regex", False),
        ("set a timer for 10 minutes", "productivity_timer", "regex", False),
        ("take a note: buy coffee", "productivity_note", "regex", False),
        # --- Tier 2: RapidFuzz (3) ---
        ("what tme is it", "system_time", "rapidfuzz", False),
        ("sarch my notes", "knowledge_query", "rapidfuzz", False),
        ("paly music", "media_play", "rapidfuzz", False),
        # --- Tier 3: MiniLM semantic paraphrases (4) ---
        ("umbrella rain outside", "web_weather", "minilm", False),
        ("laptop battery charged", "system_status", "minilm", False),
        ("relaxing song track", "media_play", "minilm", False),
        ("workstation locked secure", "security_lock", "minilm", False),
        # --- Low confidence -> "Did you mean X?" (2) ---
        ("ambiguous_temp check", "web_weather", "minilm", True),
        ("sys stat", "system_status", "rapidfuzz", True),
        # --- Unmatched (1) ---
        ("purple elephants dance on mars", None, None, False),
    ],
)
def test_20_sample_commands_across_all_nlu_tiers(
    command: str,
    expected_intent: str | None,
    expected_tier: str | None,
    expected_clarify: bool,
) -> None:
    router = _build_router()
    match = router.match(command)

    if expected_intent is None:
        assert match is None
        return

    assert match is not None
    assert match.intent == expected_intent
    assert match.matched_by == expected_tier
    assert match.needs_clarification is expected_clarify
    assert 0.0 <= match.confidence <= 1.0
    if expected_clarify:
        assert match.suggested_phrase is not None


def test_regex_extracts_named_parameters() -> None:
    router = _build_router()

    app_match = router.match("open calculator")
    assert app_match is not None and app_match.params == {"app": "calculator"}

    timer_match = router.match("set a timer for 10 minutes")
    assert timer_match is not None and timer_match.params == {"duration": "10 minutes"}

    close_match = router.match("Close Chrome")
    assert close_match is not None
    assert close_match.intent == "system_close_app"
    assert close_match.params == {"app": "Chrome"}

    stop_browser = router.match("stop the browser")
    assert stop_browser is not None and stop_browser.intent == "system_close_app"

    # Media stop and exit must not be hijacked by system_close_app.
    media_stop = router.match("stop the music")
    assert media_stop is not None and media_stop.intent == "media_pause"
    exit_quit = router.match("quit swiby")
    assert exit_quit is not None and exit_quit.intent == "system_exit"


def test_main_clarification_i_mean_override(tmp_path: Path) -> None:
    class _StubTts:
        name = "stub"

        def __init__(self) -> None:
            self.spoken: list[str] = []

        def speak(self, text: str) -> None:
            self.spoken.append(text)

    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby]\nentries: []\n",
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    router = _build_router()
    state = SessionState()
    tts = _StubTts()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        r1 = _emit_and_speak(
            base_cfg,
            TranscriptionResult("ambiguous_temp check", "en", 0.99),
            0.5,
            0.5,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
        )
        assert r1.startswith("Did you mean ")

        r2 = _emit_and_speak(
            base_cfg,
            TranscriptionResult("I mean stop the browser.", "en", 0.99),
            0.5,
            0.5,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
        )
        assert "Matched intent system_close_app" in r2
        assert state.pending_clarification is None


def test_main_did_you_mean_clarification_flow(tmp_path: Path) -> None:
    class _StubTts:
        name = "stub"

        def __init__(self) -> None:
            self.spoken: list[str] = []

        def speak(self, text: str) -> None:
            self.spoken.append(text)

    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby]\nentries: []\n",
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    router = _build_router()
    state = SessionState()
    tts = _StubTts()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        r1 = _emit_and_speak(
            base_cfg,
            TranscriptionResult("ambiguous_temp check", "en", 0.99),
            0.5,
            0.5,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
        )
        assert r1.startswith("Did you mean ")
        assert state.pending_clarification is not None

        r2 = _emit_and_speak(
            base_cfg,
            TranscriptionResult("yes", "en", 0.99),
            0.3,
            0.5,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
        )
        assert "Matched intent web_weather" in r2
        assert state.pending_clarification is None


@pytest.mark.parametrize(
    ("command", "expected_intent"),
    [
        ("set volume to 65", "system_volume"),
        ("mute", "system_volume"),
        ("increase screen brightness", "system_brightness"),
        ("take a screenshot", "system_screenshot"),
        ("find file budget", "system_file_search"),
        ("list my notes", "productivity_note_list"),
        ("add buy coffee to my todo list", "productivity_todo_add"),
        ("show my todo list", "productivity_todo_list"),
        ("mark buy coffee as done", "productivity_todo_done"),
        ("remind me to stretch in 10 minutes", "productivity_reminder"),
    ],
)
def test_system_and_productivity_intent_routing(
    command: str, expected_intent: str
) -> None:
    router = _build_router()
    match = router.match(command)
    assert match is not None
    assert match.intent == expected_intent
    assert match.needs_clarification is False


def test_emit_and_speak_executes_productivity_via_orchestrator(tmp_path: Path) -> None:
    from agents.productivity_agent import ProductivityAgent
    from core.config import ProductivityConfig
    from orchestrator.gate import Orchestrator, PermissionGate

    class _StubTts:
        name = "stub"

        def __init__(self) -> None:
            self.spoken: list[str] = []

        def speak(self, text: str) -> None:
            self.spoken.append(text)

    base_cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocabulary.yaml"
    vocab_path.write_text(
        "wake_words:\n  canonical: swiby\n  variants: [swiby]\nentries: []\n",
        encoding="utf-8",
    )
    corrector = VocabularyCorrector(
        NluConfig(
            vocabulary_path=vocab_path,
            wake_word_threshold=78.0,
            fuzzy_threshold=82.0,
            metaphone_min_score=60.0,
            metaphone_bonus=15.0,
            min_token_length=3,
        )
    )
    router = _build_router()
    state = SessionState()
    tts = _StubTts()

    with KnowledgeBase(tmp_path / "swiby.db") as kb:
        prod_agent = ProductivityAgent(kb=kb, config=ProductivityConfig(default_timer_minutes=5))
        orch = Orchestrator([prod_agent], gate=PermissionGate())
        resp = _emit_and_speak(
            base_cfg,
            TranscriptionResult("add buy milk to my todo list", "en", 0.99),
            0.5,
            0.5,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
            orchestrator=orch,
        )
        assert "Added to-do number 1: buy milk." == resp
        assert len(kb.list_todos()) == 1


@pytest.mark.parametrize(
    ("command", "expected_intent"),
    [
        ("weather in Hyderabad tomorrow", "web_weather"),
        ("wikipedia summary of python", "web_wikipedia"),
        ("tell me about Alan Turing", "web_search"),
        ("search for Python decorators", "web_search"),
        ("find information about RAG", "web_search"),
        ("find websites explaining vector databases", "web_search"),
        ("what are the advantages of Python", "web_search"),
        ("news headlines", "web_news"),
        ("set my city to Hyderabad", "web_set_preference"),
        ("change my default city to Vijayawada", "web_set_preference"),
        ("what is my default city", "web_get_preference"),
    ],
)
def test_web_intent_routing(command: str, expected_intent: str) -> None:
    router = _build_router()
    match = router.match(command)
    assert match is not None
    assert match.intent == expected_intent
    assert match.needs_clarification is False
