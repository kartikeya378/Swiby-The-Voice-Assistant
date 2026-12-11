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


def test_task_b_correction_prefixes_title_preservation_and_narrow_on_youtube(tmp_path: Path) -> None:
    from core.config import ProductivityConfig, SystemAgentConfig, load_config
    from kb.store import KnowledgeBase
    from main import SessionState, _handle_nlu
    from nlu.corrector import clean_command_fillers_and_duplicates
    from nlu.router import IntentRouter
    from orchestrator.gate import Orchestrator, PermissionGate
    from orchestrator.planner import Planner
    from agents.productivity_agent import ProductivityAgent
    from agents.system_agent import (
        AllowlistedApp,
        FileSearchConfig,
        SystemActions,
        SystemAgent,
        SystemAllowlist,
    )
    from security.speaker_id import VerificationResult

    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    vocab_path = tmp_path / "vocab.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))
    router = IntentRouter(
        intents_path=Path(__file__).resolve().parent.parent / "config" / "intents.yaml",
        filler_words=cfg.nlu.filler_words,
        enable_semantic=False,
    )

    # Leading correction prefixes strip ONLY at start, never mid-sentence.
    assert clean_command_fillers_and_duplicates("No, I mean open YouTube.", cfg.nlu.filler_words) == "open YouTube."
    assert clean_command_fillers_and_duplicates("no open notepad", cfg.nlu.filler_words) == "open notepad"
    assert clean_command_fillers_and_duplicates("I said open Chrome", cfg.nlu.filler_words) == "open Chrome"
    assert clean_command_fillers_and_duplicates("Sorry, open Notepad", cfg.nlu.filler_words) == "open Notepad"
    assert clean_command_fillers_and_duplicates("Actually, what time is it", cfg.nlu.filler_words) == "what time is it"
    assert clean_command_fillers_and_duplicates("Wait, pause", cfg.nlu.filler_words) == "pause"
    assert clean_command_fillers_and_duplicates("play No Scrubs", cfg.nlu.filler_words) == "play No Scrubs"
    assert clean_command_fillers_and_duplicates("play I Said Yes", cfg.nlu.filler_words) == "play I Said Yes"

    # Only exact "that was wrong, I said X" triggers vocabulary learning.
    m_learn = router.match("that was wrong, I said Notepad")
    assert m_learn is not None and m_learn.intent == "vocab_correct_previous"
    m_i_said = router.match("I said open Chrome")
    assert m_i_said is not None and m_i_said.intent == "system_open_app"
    m_no_i_mean = router.match("No, I mean open YouTube.")
    assert m_no_i_mean is not None and m_no_i_mean.intent == "system_open_app"
    assert m_no_i_mean.params.get("app") == "YouTube"

    # Condition 2: narrow exclusion — known app opens keep system_open_app; "open video on YouTube" goes to search.
    for app_cmd, expected_app in (
        ("open YouTube", "YouTube"),
        ("open YouTube Music", "YouTube Music"),
        ("open Spotify", "Spotify"),
        ("open notepad", "notepad"),
    ):
        hit = router.match(app_cmd)
        assert hit is not None and hit.intent == "system_open_app"
        assert hit.params.get("app", "").lower() == expected_app.lower()

    m_vid_yt = router.match("Open video on YouTube")
    assert m_vid_yt is not None and m_vid_yt.intent == "media_search_youtube"
    assert m_vid_yt.params.get("query") == "video"

    # End-to-end: bare "no" cancels pending "Did you mean...?" before filler stripping;
    # "No, open Notepad, then set a timer for 5 minutes" opens Notepad and sets a 5-min timer (zero "that app").
    opened_apps: list[str] = []
    sys_agent = SystemAgent(
        SystemAgentConfig(allowlist_path=Path(__file__).resolve().parent.parent / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps={"notepad": AllowlistedApp(key="notepad", aliases=("notepad",), command=("notepad.exe",))},
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(open_app_fn=lambda a: opened_apps.append(a.key) or f"Opened {a.key}.", is_app_running_fn=lambda _a: True),
    )
    high = VerificationResult(verified=True, score=0.85, threshold=0.20, high_confidence=True)
    with KnowledgeBase(tmp_path / "task_b.db") as kb:
        prod_agent = ProductivityAgent(kb, ProductivityConfig())
        orch = Orchestrator([sys_agent, prod_agent], gate=PermissionGate())
        planner = Planner(router=router, registry=orch.registry)
        session = SessionState()

        # Bare "no" cancels pending clarification before filler stripping.
        from nlu.router import IntentMatch
        session.pending_clarification = IntentMatch(
            intent="system_time", params={}, confidence=0.5, needs_clarification=True, suggested_phrase="tell you the time"
        )
        res_cancel = _handle_nlu("no", corrector, router, kb, session, orchestrator=orch, planner=planner, verification=high)
        assert res_cancel.intent == "clarify_denied"
        assert res_cancel.response_text == "Okay, skipped."

        # Compound "No, open Notepad, then set a timer for 5 minutes" runs cleanly.
        res_compound = _handle_nlu(
            "No, open Notepad, then set a timer for 5 minutes",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            verification=high,
        )
        assert opened_apps == ["notepad"]
        assert "that app" not in res_compound.response_text.lower()
        assert "timer" in res_compound.response_text.lower()


def test_task_c_clarifications_use_only_user_words_and_missing_slots(tmp_path: Path) -> None:
    from agents.productivity_agent import ProductivityAgent
    from core.config import ProductivityConfig, load_config
    from kb.store import KnowledgeBase
    from main import SessionState, _handle_nlu
    from nlu.router import IntentRouter, _build_safe_clarification
    from orchestrator.gate import Orchestrator, PermissionGate
    from orchestrator.planner import Planner
    from security.audit import AuditLogger, verify_audit_log
    from security.speaker_id import VerificationResult
    from tests.test_media_agent import TrackedMediaWindow, _make_media_harness
    from tests.test_router_20_commands import _FakeMiniLMEncoder

    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    vocab_path = tmp_path / "vocab.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))
    router = IntentRouter(
        intents_path=intents_path,
        filler_words=cfg.nlu.filler_words,
        encoder=_FakeMiniLMEncoder(),
    )

    scheduled_durations: list[int] = []
    audit_path = tmp_path / "audit.jsonl"
    audit_logger = AuditLogger(audit_path)
    high = VerificationResult(verified=True, score=0.90, threshold=0.20, high_confidence=True)
    session = SessionState()
    media_agent, media_state, _ = _make_media_harness(
        tmp_path,
        context_memory=session.context_memory,
    )

    with KnowledgeBase(tmp_path / "task_c.db") as kb:
        prod_agent = ProductivityAgent(kb, ProductivityConfig())
        orig_set_timer = prod_agent._handle_timer

        def _spy_timer(params: dict[str, str], context):
            res = orig_set_timer(params, context)
            if res.success and "seconds" in res.data:
                scheduled_durations.append(int(res.data["seconds"]))
            return res

        prod_agent._handle_timer = _spy_timer  # type: ignore[method-assign]
        orch = Orchestrator([media_agent, prod_agent], gate=PermissionGate(audit_logger=audit_logger), audit_logger=audit_logger)
        planner = Planner(router=router, registry=orch.registry)

        # 1) "YouTube music and search for Jailer 2" must never suggest "lo-fi"; "yes" searches Jailer 2.
        router_rf = IntentRouter(
            intents_path=intents_path,
            filler_words=cfg.nlu.filler_words,
            enable_semantic=False,
        )
        r1 = _handle_nlu(
            "YouTube music and search for Jailer 2",
            corrector,
            router_rf,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r1.response_text == "Did you mean search for Jailer 2 on YouTube Music?"
        assert "lo-fi" not in r1.response_text.lower()
        assert "lofi" not in r1.response_text.lower()
        r1_yes = _handle_nlu(
            "yes",
            corrector,
            router_rf,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert "jailer 2" in r1_yes.response_text.lower()
        assert any("Jailer" in url and "music.youtube.com" in url for url in media_state["opened_urls"])

        # 2) Unseen number (17 minutes) & unseen query ("Quantum Bananas") in no YAML example.
        r_timer = _handle_nlu(
            "please timer for 17 minutes",
            corrector,
            router_rf,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r_timer.response_text == "Did you mean set a timer for 17 minutes?"
        assert "ten" not in r_timer.response_text.lower()
        r_timer_yes = _handle_nlu(
            "yes",
            corrector,
            router_rf,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert "17 minute" in r_timer_yes.response_text.lower()
        assert scheduled_durations[-1] == 17 * 60

        safe_phrase, params, missing = _build_safe_clarification(
            "media_search_youtube_music", "youtube music quantum bananas"
        )
        assert safe_phrase == "search for quantum bananas on YouTube Music"
        assert params == {"query": "quantum bananas", "service": "youtube_music"}
        assert missing is None

        # Clarification must never leak YAML example slot words for unrelated user text.
        forbidden_leaks = ("lo-fi", "ten minutes", "adam", "lovelace", "hyderabad", "bike key", "buy milk")
        for sample in (
            "Pad timer for 17 minutes",
            "youtube music foo search",
            "close the window please",
            "youtube open search",
        ):
            hit = router.match(sample)
            if hit is not None and hit.suggested_phrase:
                low_s = hit.suggested_phrase.lower()
                for leak in forbidden_leaks:
                    assert leak not in low_s

        # 3) Missing slot asks directly (never "Did you mean productivity_timer?"); "yes" does not execute;
        #    answering "13 minutes" executes exact value.
        r_missing = _handle_nlu(
            "my timers",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert "productivity_timer" not in r_missing.response_text
        assert r_missing.response_text == "For how long should I set the timer?"
        assert session.pending_missing_slot is not None

        r_yes_empty = _handle_nlu(
            "yes",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r_yes_empty.response_text == "For how long should I set the timer?"
        count_before = len(scheduled_durations)

        r_fill = _handle_nlu(
            "13 minutes",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert "13 minute" in r_fill.response_text.lower()
        assert len(scheduled_durations) == count_before + 1
        assert scheduled_durations[-1] == 13 * 60

        audit_check = verify_audit_log(audit_path)
        assert audit_check.valid, audit_check.error


def test_task_d_two_app_choice_partial_understanding_and_regressions(
    tmp_path: Path, monkeypatch
) -> None:
    import time as _time_mod
    from agents.productivity_agent import ProductivityAgent
    from agents.system_agent import (
        AllowlistedApp,
        FileSearchConfig,
        SystemActions,
        SystemAgent,
        SystemAllowlist,
    )
    from core.config import ProductivityConfig, SystemAgentConfig, load_config
    from kb.store import KnowledgeBase
    from main import SessionState, _handle_nlu
    from nlu.router import IntentRouter
    from orchestrator.gate import Orchestrator, PermissionGate
    from orchestrator.planner import Planner
    from security.audit import AuditLogger, verify_audit_log
    from security.speaker_id import VerificationResult
    from tests.test_media_agent import TrackedMediaWindow, _make_media_harness

    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
    intents_path = Path(__file__).resolve().parent.parent / "config" / "intents.yaml"
    vocab_path = tmp_path / "vocab.yaml"
    _write_vocab(vocab_path)
    corrector = VocabularyCorrector(_make_nlu_config(vocab_path))

    opened_apps: list[str] = []
    closed_apps: list[str] = []

    apps = {
        "notepad": AllowlistedApp(key="notepad", aliases=("notepad",), command=("notepad.exe",)),
        "pycharm": AllowlistedApp(key="pycharm", aliases=("pycharm",), command=("pycharm64.exe",)),
        "youtube": AllowlistedApp(key="youtube", aliases=("youtube",), command=("chrome.exe",)),
        "youtube music": AllowlistedApp(
            key="youtube music", aliases=("youtube music",), command=("chrome.exe",)
        ),
    }
    sys_agent = SystemAgent(
        SystemAgentConfig(allowlist_path=Path(__file__).resolve().parent.parent / "config" / "allowlist.yaml"),
        allowlist=SystemAllowlist(
            apps=apps,
            file_search=FileSearchConfig((), 5, 3),
            screenshots_dir=tmp_path,
        ),
        actions=SystemActions(
            open_app_fn=lambda a: opened_apps.append(a.key) or f"Opened {a.key}.",
            close_app_fn=lambda a: closed_apps.append(a.key) or f"Closed {a.key}.",
            is_app_running_fn=lambda _a: True,
        ),
    )
    router = IntentRouter(
        intents_path=intents_path,
        filler_words=cfg.nlu.filler_words,
        known_apps=(alias for app in apps.values() for alias in (app.key, *app.aliases)),
        enable_semantic=False,
    )

    fake_now = [1000.0]
    monkeypatch.setattr(_time_mod, "monotonic", lambda: fake_now[0])

    audit_path = tmp_path / "audit_d.jsonl"
    audit_logger = AuditLogger(audit_path)
    high = VerificationResult(verified=True, score=0.90, threshold=0.20, high_confidence=True)
    session = SessionState()
    media_agent, media_state, _ = _make_media_harness(
        tmp_path,
        entries_fn=lambda q: [
            {
                "id": "dQw4w9WgXcQ",
                "title": f"{q} Official Audio",
                "channel": "Test Artist",
                "duration": 210,
                "is_live": False,
            }
        ],
        context_memory=session.context_memory,
    )
    media_state["untracked_windows"] = [
        TrackedMediaWindow(service="youtube", hwnd=301, pid=999, exe_name="chrome.exe")
    ]

    with KnowledgeBase(tmp_path / "task_d.db") as kb:
        prod_agent = ProductivityAgent(kb, ProductivityConfig())
        orch = Orchestrator(
            [sys_agent, media_agent, prod_agent],
            gate=PermissionGate(audit_logger=audit_logger),
            audit_logger=audit_logger,
        )
        planner = Planner(router=router, registry=orch.registry)

        # 1) Two-app choice ("Open PyCharm YouTube and search for PyCharm Tutorial") opens NOTHING & asks choice.
        r_two = _handle_nlu(
            "Open PyCharm YouTube and search for PyCharm Tutorial",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r_two.response_text == "Did you mean PyCharm or YouTube?"
        assert opened_apps == []
        assert session.pending_two_app_choice is not None

        # Only "the first one", "the second one", or an app name answers it; gibberish prompts cleanly.
        r_gib = _handle_nlu(
            "pineapple",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert "first one" in r_gib.response_text.lower()
        assert opened_apps == []

        # Choosing "the second one" opens YouTube.
        r_pick2 = _handle_nlu(
            "the second one",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert opened_apps == ["youtube"]
        assert "youtube" in r_pick2.response_text.lower()
        assert session.pending_two_app_choice is None

        # Recognised command bypasses active two-app choice cleanly.
        _handle_nlu(
            "Open PyCharm or YouTube",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert session.pending_two_app_choice is not None
        r_bypass = _handle_nlu(
            "open notepad",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert opened_apps[-1] == "notepad"
        assert "notepad" in r_bypass.response_text.lower()
        assert session.pending_two_app_choice is None

        # Condition 4: two-app choice expires after >30 seconds.
        _handle_nlu(
            "Open PyCharm YouTube",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert session.pending_two_app_choice is not None
        fake_now[0] += 31.0
        count_before_exp = len(opened_apps)
        r_expired = _handle_nlu(
            "the first one",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert session.pending_two_app_choice is None
        assert len(opened_apps) == count_before_exp
        assert r_expired.handled is False

        # 2) Partial understanding: longest alias prefix opens ONLY that app and holds 30s search slot.
        r_partial = _handle_nlu(
            "open YouTube Music qwerty blabla",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert opened_apps[-1] == "youtube music"
        assert r_partial.response_text == (
            "I opened YouTube Music but didn't understand 'qwerty blabla'. What should I search for?"
        )
        assert session.pending_partial_search is not None

        # Recognised command clears partial slot and routes normally.
        r_cmd_during_partial = _handle_nlu(
            "what time is it",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert "it is " in r_cmd_during_partial.response_text.lower()
        assert session.pending_partial_search is None

        # Answering the partial search slot searches that opened service.
        r_partial2 = _handle_nlu(
            "open YouTube flibberish",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert opened_apps[-1] == "youtube"
        assert "I opened YouTube but didn't understand 'flibberish'" in r_partial2.response_text
        _handle_nlu(
            "Python tutorial",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert any("Python" in u and "youtube.com/results" in u for u in media_state["opened_urls"])
        assert session.pending_partial_search is None

        # 3) Required regression checks.
        r_now_never = _handle_nlu(
            "play Now or Never",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r_now_never.intent in {"media_play", "media_play_youtube"}
        assert "now or never" in r_now_never.response_text.lower()

        r_close_it = _handle_nlu(
            "close it",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r_close_it.intent == "media_close"
        assert len(media_state["closed_hwnds"]) >= 1

        media_state["untracked_windows"] = [
            TrackedMediaWindow(service="youtube", hwnd=302, pid=998, exe_name="chrome.exe")
        ]
        r_cross_yt = _handle_nlu(
            "Cross YouTube",
            corrector,
            router,
            kb,
            session,
            orchestrator=orch,
            planner=planner,
            audit_logger=audit_logger,
            verification=high,
        )
        assert r_cross_yt.intent == "media_close"
        assert 302 in media_state["closed_hwnds"]

        r_plan2 = planner.build_plan("open notepad then set a timer for five minutes", source="voice")
        assert [s.intent for s in r_plan2.steps] == ["system_open_app", "productivity_timer"]

        audit_check = verify_audit_log(audit_path)
        assert audit_check.valid, audit_check.error
