"""Tests for NLU vocabulary correction, wake-word stripping, and learning commands."""

from __future__ import annotations

from pathlib import Path

import yaml

from core.config import NluConfig
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentRouter, parse_spelled_word


def _make_nlu_config(vocab_path: Path) -> NluConfig:
    return NluConfig(
        vocabulary_path=vocab_path,
        wake_word_threshold=78.0,
        fuzzy_threshold=82.0,
        metaphone_min_score=60.0,
        metaphone_bonus=15.0,
        min_token_length=3,
    )


def _write_vocab(path: Path) -> None:
    payload = {
        "wake_words": {
            "canonical": "swiby",
            "variants": [
                "swiby",
                "swee-bee",
                "sweeby",
                "swivy",
                "sweaty",
                "dooby",
                "doobie",
            ],
        },
        "entries": [
            {"word": "swiby", "heard_as": ["swee-bee", "sweeby", "swivy"]},
            {"word": "kubernetes", "heard_as": ["cube nettles"]},
            {"word": "spotify", "heard_as": ["spot if i"]},
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_strip_wake_word_variants_and_fuzzy(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))

    assert corrector.extract_wake_word("Swiby, what time is it?") == (True, "what time is it?")
    assert corrector.extract_wake_word("Hey, swiby, what time is it?") == (
        True,
        "what time is it?",
    )
    assert corrector.extract_wake_word("Okay Swiby, hello") == (True, "hello")
    assert corrector.extract_wake_word("Swee-bee, learn a word") == (True, "learn a word")
    assert corrector.extract_wake_word("Swee bee open notes") == (True, "open notes")
    assert corrector.extract_wake_word("Dooby, open chrome") == (True, "open chrome")
    assert corrector.extract_wake_word("Hey, doobie, check weather") == (True, "check weather")
    assert corrector.extract_wake_word("Sweetie, check weather") == (
        False,
        "Sweetie, check weather",
    )
    assert corrector.strip_wake_word("Sweeby open notes") == "open notes"
    assert corrector.strip_wake_word("Swivy: check weather") == "check weather"
    assert corrector.strip_wake_word("Sweaty, tell me a joke") == "tell me a joke"
    assert corrector.strip_wake_word("Sweebee, hello") == "hello"
    assert corrector.extract_wake_word("open notes") == (False, "open notes")


def test_corrector_applies_heard_as_rapidfuzz_and_metaphone(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))

    # Multi-word heard_as phrase
    assert corrector.correct("open spot if i please") == "open spotify please"
    # RapidFuzz + Metaphone fuzzy match ("kubernetis" -> "kubernetes")
    assert corrector.correct("check kubernetis status") == "check kubernetes status"
    # Real mid-sentence word "sweet" must not be rewritten to "swiby"
    assert corrector.correct("play sweet dreams") == "play sweet dreams"


def test_add_alias_and_add_word_persist_to_yaml(tmp_path: Path) -> None:
    vocab_path = tmp_path / "vocabulary.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))

    canonical, alias = corrector.add_alias("docker", "dog car.")
    assert canonical == "docker"
    assert alias == "dog car"

    learned = corrector.add_word("tailscale")
    assert learned == "tailscale"

    reloaded = VocabularyCorrector(_make_nlu_config(vocab_path))
    assert reloaded.correct("restart dog car") == "restart docker"
    assert reloaded.correct("check tailscale") == "check tailscale"


def test_router_matches_correction_and_spelling_commands() -> None:
    router = IntentRouter()

    m1 = router.match("that was wrong, I said spotify.")
    assert m1 is not None
    assert m1.intent == "vocab_correct_previous"
    assert m1.params["canonical"] == "spotify"

    m2 = router.match("That was wrong. I said Kubernetes")
    assert m2 is not None
    assert m2.intent == "vocab_correct_previous"
    assert m2.params["canonical"] == "Kubernetes"

    m3 = router.match("learn a new word, spell it k u b e r n e t e s.")
    assert m3 is not None
    assert m3.intent == "vocab_learn_spelled_word"
    assert parse_spelled_word(m3.params["spoken_letters"]) == "kubernetes"

    assert parse_spelled_word("double u a i t") == "wait"
    assert parse_spelled_word("S-W-I-B-Y") == "swiby"
    assert router.match("what is the weather") is None


def test_router_matches_exit_phrases_only_as_standalone_commands() -> None:
    router = IntentRouter()

    for phrase in ("bye", "Bye!", "Goodbye.", "bye-bye", "bye swiby", "goodbye swee-bee"):
        match = router.match(phrase)
        assert match is not None
        assert match.intent == "system_exit"

    assert router.match("tell john I said bye") is None
    assert router.match("buy milk") is None


def test_repeated_wake_echo_and_questions_never_trigger_security_lock(tmp_path: Path) -> None:
    from tests.test_router_20_commands import _FakeMiniLMEncoder

    vocab_path = tmp_path / "vocabulary.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))

    # Repeated wake words strip down cleanly to empty string instead of leaving "swiby swiby".
    assert corrector.strip_wake_word("Swiby Swee-bee Swee-bee") == ""
    assert corrector.strip_wake_word("Swiby, Swee-bee, open notepad") == "open notepad"

    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    router_sem = IntentRouter(intents_path=intents_path, encoder=_FakeMiniLMEncoder())
    router_no_sem = IntentRouter(intents_path=intents_path, enable_semantic=False)

    for router in (router_sem, router_no_sem):
        for safe_phrase in ("swiby swiby", "Why did you lock my computer?", "Did you lock the screen?"):
            hit = router.match(safe_phrase)
            assert hit is None or hit.intent != "security_lock"


def test_context_rules_correct_connectors_and_protect_titles(tmp_path: Path) -> None:
    real_vocab = Path(__file__).resolve().parent.parent / "config" / "vocabulary.yaml"
    corrector = VocabularyCorrector(_make_nlu_config(real_vocab))

    # Connector "dan" / "den" / "than" -> "then" after comma or app/command and before command verb.
    assert (
        corrector.correct("Open YouTube Music dan play relaxing music")
        == "Open YouTube Music then play relaxing music"
    )
    assert (
        corrector.correct("Open Notepad, den set a timer for five minutes")
        == "Open Notepad, then set a timer for five minutes"
    )
    assert (
        corrector.correct("Open Chrome than search for Python")
        == "Open chrome then search for Python"
    )
    assert (
        corrector.correct("Open YouTube, dan unsearch Python")
        == "Open YouTube, then search Python"
    )

    # Search mishearings after "and" / "then" / app name and before "for" or query.
    assert (
        corrector.correct("Open YouTube and unsearch for Python")
        == "Open YouTube and search for Python"
    )
    assert (
        corrector.correct("Open YouTube and unsearched Python tutorial")
        == "Open YouTube and search Python tutorial"
    )
    assert (
        corrector.correct("Open YouTube and switch for Python tutorial")
        == "Open YouTube and search for Python tutorial"
    )
    assert (
        corrector.correct("Open YouTube and such for Python")
        == "Open YouTube and search for Python"
    )
    assert (
        corrector.correct("Open YouTube then serch Python")
        == "Open YouTube then search Python"
    )
    assert (
        corrector.correct("Open YouTube switch for Python")
        == "Open YouTube search for Python"
    )

    # Protected song titles and non-boundary phrases must remain intact.
    for protected in (
        "play Now or Never",
        "play Such a Fun",
        "play Rock and Such a Song",
        "play Dan the Man",
        "Open chrome and switch tab",
        "Open chrome and switch to YouTube",
        "bigger than open chrome",
        "Now, such fun!",
    ):
        assert corrector.correct(protected) == protected

    # Calling add_word on a copied vocab file must preserve context_rules.
    copied_vocab = tmp_path / "vocabulary.yaml"
    copied_vocab.write_text(real_vocab.read_text(encoding="utf-8"), encoding="utf-8")
    copied_corrector = VocabularyCorrector(_make_nlu_config(copied_vocab))
    copied_corrector.add_word("spotify")
    reloaded = VocabularyCorrector(_make_nlu_config(copied_vocab))
    assert reloaded.correct("Open chrome than open Notepad") == "Open chrome then open Notepad"
