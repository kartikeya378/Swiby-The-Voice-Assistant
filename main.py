"""Swiby entry point: wake word (Swiby/Swee-bee/Dooby or openWakeWord) + push-to-talk."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import getpass
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from core.audio import (
    AudioCapture,
    AudioDeviceSnapshot,
    clear_audio_buffer,
    get_default_devices,
    normalize_audio,
    remove_low_freq_rumble,
    save_wav_pcm16,
    select_preferred_input_device,
)
from agents.knowledge_agent import KnowledgeAgent
from agents.media_agent import MediaAgent
from agents.productivity_agent import ProductivityAgent
from agents.system_agent import SystemAgent
from agents.web_agent import WebAgent
from core.config import AppConfig, load_config
from core.hotkey import PushToTalkListener
from core.stt import TranscriptionResult, WhisperSTT
from core.tts import TTSEngine, create_tts
from core.vad import SileroVAD
from core.wake import VadSttWakeDetector, WakeDetector, WakeOutcome
from kb.store import KnowledgeBase
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentMatch, IntentRouter, parse_spelled_word
from orchestrator.base import AgentContext
from orchestrator.context import ContextMemory
from orchestrator.gate import Orchestrator, PermissionGate
from orchestrator.planner import (
    PendingPlanContinuation,
    Planner,
    split_command_clauses,
)
from orchestrator.routines import RoutineManager
from orchestrator.undo import UndoStack
from security.audit import AuditLogger
from security.lockout import LockoutManager
from security.speaker_id import SpeakerVerifier, VerificationResult

logger = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "settings.yaml"


_CONFIRM_WORDS = {"yes", "yeah", "yep", "sure", "correct", "confirm", "do it"}
_DENY_WORDS = {"no", "nope", "cancel", "never mind"}
_CLARIFY_OVERRIDE_RE = re.compile(
    r"^\s*(?:no[,.\s]+)?(?:i mean|i meant|actually)[,:\s]+(.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
PENDING_SLOT_TTL_SECONDS = 30.0
_FIRST_CHOICE_WORDS = frozenset({"the first one", "first one", "first", "1st", "one", "1"})
_SECOND_CHOICE_WORDS = frozenset({"the second one", "second one", "second", "2nd", "two", "2"})


@dataclass(frozen=True)
class PendingTwoAppChoice:
    """Ambiguous two-app prompt holding choices with a 30s expiration."""

    apps: tuple[tuple[str, str], ...]
    expires_at: float


@dataclass(frozen=True)
class PendingPartialSearch:
    """Pending search query slot after opening the longest-prefix app."""

    app_key: str
    display_name: str
    service: str | None
    expires_at: float


@dataclass(frozen=True)
class PendingMissingSlot:
    """Pending clarification waiting for a missing required parameter."""

    match: IntentMatch
    raw_transcript: str
    expires_at: float


@dataclass
class SessionState:
    """Mutable per-session NLU and agentic orchestration context."""

    last_raw_transcript: str | None = None
    followup_until: float | None = None
    pending_clarification: IntentMatch | None = None
    pending_raw_transcript: str | None = None
    pending_missing_slot: PendingMissingSlot | None = None
    pending_two_app_choice: PendingTwoAppChoice | None = None
    pending_partial_search: PendingPartialSearch | None = None
    context_memory: ContextMemory = field(default_factory=ContextMemory)
    undo_stack: UndoStack = field(default_factory=UndoStack)
    pending_plan: PendingPlanContinuation | None = None
    last_intent: str = ""


@dataclass(frozen=True)
class NluOutcome:
    """Result of normalizing and routing one transcript."""

    response_text: str
    handled: bool
    should_exit: bool = False
    intent: str = "unmatched"
    succeeded: bool = True


def _default_verification(verification: VerificationResult | None) -> VerificationResult:
    if verification is not None:
        return verification
    return VerificationResult(
        verified=True,
        score=1.0,
        threshold=0.0,
        high_confidence=True,
    )


def _execute_intent(
    match: IntentMatch,
    corrector: VocabularyCorrector,
    state: SessionState,
    gate: PermissionGate | None = None,
    verification: VerificationResult | None = None,
    orchestrator: Orchestrator | None = None,
    raw_transcript: str = "",
    normalized_transcript: str = "",
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
    audit_logger: AuditLogger | None = None,
) -> NluOutcome:
    """Gate and execute a confirmed NLU intent."""
    effective_verification = _default_verification(verification)
    active_gate = gate if gate is not None else PermissionGate(audit_logger=audit_logger)

    if match.intent in {
        "system_exit",
        "vocab_correct_previous",
        "vocab_learn_spelled_word",
        "system_undo",
        "routine_list",
        "plan_dry_run",
    }:
        if gate is not None and verification is not None:
            decision = gate.authorize(match.intent, "low", verification)
            if not decision.allowed:
                return NluOutcome(response_text=decision.reason, handled=True, intent=match.intent)

        if match.intent == "system_exit":
            return NluOutcome(
                response_text="Goodbye.",
                handled=True,
                should_exit=True,
                intent=match.intent,
            )

        if match.intent == "system_undo":
            undo_res = state.undo_stack.undo_last(
                audit_logger=audit_logger,
                score=effective_verification.score if verification is not None else None,
            )
            state.context_memory.record_turn(
                raw_text=raw_transcript,
                normalized_text=normalized_transcript,
                intent=match.intent,
                entities={},
                result_message=undo_res.message,
                success=undo_res.success,
            )
            return NluOutcome(response_text=undo_res.message, handled=True, intent=match.intent)

        if match.intent == "routine_list":
            routines = routine_manager.list_routines() if routine_manager is not None else ()
            if not routines:
                msg = "No routines are configured."
            else:
                msg = "Available routines: " + ", ".join(r.name for r in routines) + "."
            state.context_memory.record_turn(
                raw_text=raw_transcript,
                normalized_text=normalized_transcript,
                intent=match.intent,
                entities={},
                result_message=msg,
                success=True,
            )
            return NluOutcome(response_text=msg, handled=True, intent=match.intent)

        if match.intent == "plan_dry_run":
            target_cmd = str(match.params.get("command", "")).strip()
            active_planner = planner
            if active_planner is None and orchestrator is not None:
                # Caller without prebuilt Planner cannot re-create router here; handle gracefully.
                msg = f"Dry-run unavailable without planner for '{target_cmd}'."
            elif active_planner is not None:
                msg = active_planner.format_dry_run(
                    target_cmd,
                    audit_logger=audit_logger,
                    score=effective_verification.score if verification is not None else None,
                )
            else:
                msg = f"Dry-run unavailable for '{target_cmd}'."
            return NluOutcome(response_text=msg, handled=True, intent=match.intent)

        if match.intent == "vocab_correct_previous":
            if not state.last_raw_transcript:
                return NluOutcome(
                    response_text="I don't have a previous transcript to correct.",
                    handled=True,
                    intent=match.intent,
                )
            canonical, alias = corrector.add_alias(
                canonical_word=str(match.params["canonical"]),
                heard_as=state.last_raw_transcript,
            )
            state.last_raw_transcript = None
            return NluOutcome(
                response_text=f"Got it. I'll remember {alias} means {canonical}.",
                handled=True,
                intent=match.intent,
            )

        try:
            word = parse_spelled_word(str(match.params["spoken_letters"]))
        except ValueError as exc:
            return NluOutcome(
                response_text=f"Could not learn that word: {exc}",
                handled=True,
                intent=match.intent,
            )
        learned = corrector.add_word(word)
        return NluOutcome(
            response_text=f"Learned new word: {learned}.",
            handled=True,
            intent=match.intent,
        )

    if match.intent == "routine_run" and planner is not None and orchestrator is not None:
        plan = planner.build_plan(normalized_transcript or raw_transcript, source="voice")
        if not plan.steps:
            name = str(match.params.get("routine", "")).strip()
            return NluOutcome(
                response_text=f"Routine '{name}' was not found.",
                handled=True,
                intent=match.intent,
            )
        exec_res = planner.execute_plan(
            plan,
            orchestrator,
            effective_verification,
            audit_logger=audit_logger,
        )
        state.pending_plan = exec_res.pending_continuation
        state.context_memory.record_turn(
            raw_text=raw_transcript,
            normalized_text=normalized_transcript,
            intent=match.intent,
            entities={"routine": plan.routine_name or ""},
            result_message=exec_res.message,
            success=exec_res.success,
        )
        return NluOutcome(response_text=exec_res.message, handled=True, intent=match.intent)

    if orchestrator is not None:
        ctx = AgentContext(
            speaker_score=effective_verification.score,
            high_confidence=effective_verification.high_confidence,
            raw_transcript=raw_transcript,
            normalized_transcript=normalized_transcript,
            intent=match.intent,
        )
        agent_result = orchestrator.dispatch(
            match.intent, match.params, ctx, effective_verification
        )
        if agent_result is not None:
            merged_entities = dict(match.params)
            if isinstance(agent_result.data, dict):
                for key in ("app", "location", "task", "note_id", "service"):
                    if key in agent_result.data and key not in merged_entities:
                        merged_entities[key] = agent_result.data[key]
                cands = agent_result.data.get("media_session_candidates")
                if isinstance(cands, tuple) and cands:
                    state.context_memory.set_media_session(
                        service=str(agent_result.data.get("service", "youtube")),
                        query=str(agent_result.data.get("query", "")),
                        candidates=cands,
                        current_index=int(agent_result.data.get("media_session_index", 0)),
                    )
            state.context_memory.record_turn(
                raw_text=raw_transcript,
                normalized_text=normalized_transcript,
                intent=match.intent,
                entities=merged_entities,
                result_message=agent_result.message,
                success=agent_result.success,
            )
            return NluOutcome(
                response_text=agent_result.message,
                handled=True,
                intent=match.intent,
                succeeded=bool(agent_result.success),
            )

    if gate is not None and verification is not None:
        decision = active_gate.authorize(match.intent, "low", verification)
        if not decision.allowed:
            return NluOutcome(
                response_text=decision.reason,
                handled=True,
                intent=match.intent,
                succeeded=False,
            )

    msg = f"Matched intent {match.intent} ({match.confidence:.0%})."
    state.context_memory.record_turn(
        raw_text=raw_transcript,
        normalized_text=normalized_transcript,
        intent=match.intent,
        entities=dict(match.params),
        result_message=msg,
        success=True,
    )
    return NluOutcome(
        response_text=msg,
        handled=True,
        intent=match.intent,
    )


def _service_for_app_key(app_key: str) -> str | None:
    low = re.sub(r"\s+", " ", app_key.strip().lower())
    if low == "youtube music":
        return "youtube_music"
    if low == "youtube":
        return "youtube"
    if low == "spotify":
        return "spotify"
    return None


def _fill_missing_slot(pending: IntentMatch, reply_text: str) -> IntentMatch:
    """Populate a missing parameter slot from the user's follow-up reply."""
    answer = reply_text.strip(" .,!?")
    params = dict(pending.params)
    intent = pending.intent

    if intent == "productivity_timer":
        params["duration"] = answer
    elif intent in {"system_open_app", "system_close_app"}:
        params["app"] = answer
    elif intent == "productivity_note":
        params["text"] = answer
    elif intent == "productivity_todo_add":
        params["task"] = answer
    elif intent in {"productivity_todo_done", "knowledge_forget"}:
        params["target"] = answer
    elif intent == "knowledge_remember":
        params["fact"] = answer
    elif intent == "web_set_preference":
        params["city"] = answer
    elif intent in {"web_wikipedia", "web_explain", "web_research", "web_pros_cons"}:
        params["topic"] = answer
    elif intent == "web_fact_check":
        params["claim"] = answer
    elif intent == "routine_run":
        params["routine"] = answer
    elif intent == "plan_dry_run":
        params["command"] = answer
    elif intent == "productivity_reminder":
        m_rem = re.match(r"^(?P<text>.+?)\s+in\s+(?P<dur>.+)$", answer, flags=re.IGNORECASE)
        if m_rem:
            params["text"] = m_rem.group("text").strip()
            params["duration"] = m_rem.group("dur").strip()
        else:
            params["text"] = answer
    else:
        params["query"] = answer

    return IntentMatch(
        intent=intent,
        params=params,
        confidence=1.0,
        matched_by="clarification",
    )


def _resolve_two_app_answer(
    answer_clean: str,
    pairs: tuple[tuple[str, str], ...],
    system_agent: SystemAgent | None,
) -> str | None:
    if answer_clean in _FIRST_CHOICE_WORDS and len(pairs) >= 1:
        return pairs[0][0]
    if answer_clean in _SECOND_CHOICE_WORDS and len(pairs) >= 2:
        return pairs[1][0]
    valid_keys = {k for k, _ in pairs}
    for key, display in pairs:
        if answer_clean in {key.lower(), display.lower()}:
            return key
    if system_agent is not None:
        resolved = system_agent.resolve_exact_app(answer_clean)
        if resolved is not None and resolved.key in valid_keys:
            return resolved.key
    return None


def _maybe_handle_open_app_edge(
    raw_app: str,
    match: IntentMatch,
    corrector: VocabularyCorrector,
    state: SessionState,
    *,
    gate: PermissionGate | None,
    verification: VerificationResult | None,
    orchestrator: Orchestrator | None,
    raw_transcript: str,
    normalized_transcript: str,
    planner: Planner | None,
    routine_manager: RoutineManager | None,
    audit_logger: AuditLogger | None,
) -> NluOutcome | None:
    """Handle ambiguous two-app targets (ask & open nothing) and partial-prefix open."""
    if orchestrator is None:
        return None
    system_agent = orchestrator.find_agent("system_open_app")
    if not isinstance(system_agent, SystemAgent):
        return None
    if system_agent.resolve_exact_app(raw_app) is not None:
        return None

    multi = system_agent.find_multiple_apps(raw_app)
    if len(multi) >= 2:
        pairs = tuple((a.key, system_agent.format_app_display_name(a)) for a in multi[:2])
        state.pending_two_app_choice = PendingTwoAppChoice(
            apps=pairs,
            expires_at=time.monotonic() + PENDING_SLOT_TTL_SECONDS,
        )
        return NluOutcome(
            response_text=f"Did you mean {pairs[0][1]} or {pairs[1][1]}?",
            handled=True,
            intent="system_open_app_choice",
        )

    partial = system_agent.match_longest_alias_prefix(raw_app)
    if partial is not None:
        matched_app, remainder = partial
        display_name = system_agent.format_app_display_name(matched_app)
        open_outcome = _execute_intent(
            IntentMatch(
                intent="system_open_app",
                params={"app": matched_app.key},
                confidence=match.confidence,
                matched_by=match.matched_by,
            ),
            corrector,
            state,
            gate=gate,
            verification=verification,
            orchestrator=orchestrator,
            raw_transcript=raw_transcript,
            normalized_transcript=normalized_transcript,
            planner=planner,
            routine_manager=routine_manager,
            audit_logger=audit_logger,
        )
        if not open_outcome.succeeded:
            return open_outcome
        state.pending_partial_search = PendingPartialSearch(
            app_key=matched_app.key,
            display_name=display_name,
            service=_service_for_app_key(matched_app.key),
            expires_at=time.monotonic() + PENDING_SLOT_TTL_SECONDS,
        )
        return NluOutcome(
            response_text=(
                f"I opened {display_name} but didn't understand '{remainder}'. "
                "What should I search for?"
            ),
            handled=True,
            intent="system_open_app",
        )
    return None


def _handle_nlu(
    raw_text: str,
    corrector: VocabularyCorrector,
    router: IntentRouter,
    kb: KnowledgeBase,
    state: SessionState,
    gate: PermissionGate | None = None,
    verification: VerificationResult | None = None,
    orchestrator: Orchestrator | None = None,
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
    audit_logger: AuditLogger | None = None,
) -> NluOutcome:
    """Normalize transcript, resolve follow-ups, plan multi-step actions, or gate single intents."""
    without_wake = corrector.strip_wake_word(raw_text)
    if raw_text.strip() and not without_wake.strip(" .,!?"):
        return NluOutcome(response_text="", handled=True, intent="wake_only")
    normalized = corrector.correct(without_wake)
    if normalized and normalized != raw_text:
        print(f"[Swiby] Normalized: {normalized}")

    resolved_followup = state.context_memory.resolve_followup(normalized)
    if resolved_followup != normalized:
        print(f"[Swiby] Resolved follow-up: {resolved_followup}")
        normalized = resolved_followup

    now_mono = time.monotonic()
    if state.pending_two_app_choice is not None and now_mono > state.pending_two_app_choice.expires_at:
        state.pending_two_app_choice = None
    if state.pending_partial_search is not None and now_mono > state.pending_partial_search.expires_at:
        state.pending_partial_search = None
    if state.pending_missing_slot is not None and now_mono > state.pending_missing_slot.expires_at:
        state.pending_missing_slot = None

    # Pending two-app choice ("Did you mean PyCharm or YouTube?") expires after ~30 s.
    if state.pending_two_app_choice is not None:
        answer_clean = normalized.strip().strip(".,!?").lower()
        if answer_clean in _DENY_WORDS:
            state.pending_two_app_choice = None
            return NluOutcome(
                response_text="Okay, cancelled.",
                handled=True,
                intent="system_open_app_cancelled",
            )
        pending_choice = state.pending_two_app_choice
        sys_agent_opt = (
            orchestrator.find_agent("system_open_app") if orchestrator is not None else None
        )
        sys_agent = sys_agent_opt if isinstance(sys_agent_opt, SystemAgent) else None
        chosen_key = _resolve_two_app_answer(answer_clean, pending_choice.apps, sys_agent)
        if chosen_key is not None:
            state.pending_two_app_choice = None
            return _execute_intent(
                IntentMatch(
                    intent="system_open_app",
                    params={"app": chosen_key},
                    confidence=1.0,
                    matched_by="clarification",
                ),
                corrector,
                state,
                gate=gate,
                verification=verification,
                orchestrator=orchestrator,
                raw_transcript=raw_text,
                normalized_transcript=normalized,
                planner=planner,
                routine_manager=routine_manager,
                audit_logger=audit_logger,
            )
        slot_match = router.match(normalized)
        if slot_match is not None and not slot_match.needs_clarification:
            state.pending_two_app_choice = None
        else:
            name1, name2 = pending_choice.apps[0][1], pending_choice.apps[1][1]
            return NluOutcome(
                response_text=f"Please say {name1}, {name2}, the first one, or the second one.",
                handled=True,
                intent="system_open_app_choice",
            )

    # Pending partial-open search slot ("I opened YouTube... What should I search for?").
    if state.pending_partial_search is not None:
        answer_clean = normalized.strip().strip(".,!?").lower()
        if answer_clean in _DENY_WORDS:
            state.pending_partial_search = None
            return NluOutcome(
                response_text="Okay, skipped.",
                handled=True,
                intent="partial_open_skipped",
            )
        slot_match = router.match(normalized)
        if slot_match is not None and not slot_match.needs_clarification:
            state.pending_partial_search = None
        else:
            partial_slot = state.pending_partial_search
            state.pending_partial_search = None
            query_text = normalized.strip(" .,!?")
            if partial_slot.service in {"youtube", "youtube_music", "spotify"}:
                target_intent = f"media_search_{partial_slot.service}"
                slot_params: dict[str, Any] = {"query": query_text, "service": partial_slot.service}
            else:
                target_intent = "web_search"
                slot_params = {"query": query_text}
            return _execute_intent(
                IntentMatch(
                    intent=target_intent,
                    params=slot_params,
                    confidence=1.0,
                    matched_by="clarification",
                ),
                corrector,
                state,
                gate=gate,
                verification=verification,
                orchestrator=orchestrator,
                raw_transcript=raw_text,
                normalized_transcript=normalized,
                planner=planner,
                routine_manager=routine_manager,
                audit_logger=audit_logger,
            )

    # Pending missing-slot clarification (asks user directly for the missing value).
    if state.pending_missing_slot is not None:
        answer_clean = normalized.strip().strip(".,!?").lower()
        if answer_clean in _DENY_WORDS:
            state.pending_missing_slot = None
            return NluOutcome(
                response_text="Okay, skipped.",
                handled=True,
                intent="clarify_denied",
            )
        if answer_clean in _CONFIRM_WORDS:
            prompt = state.pending_missing_slot.match.missing_slot_prompt or "Please provide the details."
            return NluOutcome(
                response_text=prompt,
                handled=True,
                intent=state.pending_missing_slot.match.intent,
            )
        slot_match = router.match(normalized)
        if slot_match is not None and not slot_match.needs_clarification:
            state.pending_missing_slot = None
        else:
            pending_slot = state.pending_missing_slot
            state.pending_missing_slot = None
            filled_match = _fill_missing_slot(pending_slot.match, normalized)
            return _execute_intent(
                filled_match,
                corrector,
                state,
                gate=gate,
                verification=verification,
                orchestrator=orchestrator,
                raw_transcript=raw_text,
                normalized_transcript=normalized,
                planner=planner,
                routine_manager=routine_manager,
                audit_logger=audit_logger,
            )

    # Active DuckDuckGo search follow-ups (5-minute session TTL) run before general routing.
    if orchestrator is not None:
        web_agent = orchestrator.find_agent("web_search_followup")
        if isinstance(web_agent, WebAgent):
            search_followup_params = web_agent.match_search_followup(normalized)
            if search_followup_params is not None:
                return _execute_intent(
                    IntentMatch(
                        intent="web_search_followup",
                        params=search_followup_params,
                        confidence=1.0,
                        matched_by="session",
                    ),
                    corrector,
                    state,
                    gate=gate,
                    verification=verification,
                    orchestrator=orchestrator,
                    raw_transcript=raw_text,
                    normalized_transcript=normalized,
                    planner=planner,
                    routine_manager=routine_manager,
                    audit_logger=audit_logger,
                )

    # Pending vague-query slot ("Which song or artist?") lets recognised commands bypass to normal routing.
    if orchestrator is not None:
        media_agent = orchestrator.find_agent("media_play")
        if isinstance(media_agent, MediaAgent) and media_agent.has_pending_query_clarification():
            answer_clean = normalized.strip().strip(".,!?").lower()
            if answer_clean in _DENY_WORDS:
                media_agent.clear_pending_query_clarification()
                return NluOutcome(
                    response_text="Okay, cancelled.",
                    handled=True,
                    intent="media_play_cancelled",
                )
            slot_match = router.match(normalized)
            is_recognised_command = (
                slot_match is not None
                and not slot_match.needs_clarification
            )
            if is_recognised_command:
                media_agent.clear_pending_query_clarification()
            else:
                saved_service, slot_active = media_agent.consume_pending_query_clarification()
                if slot_active:
                    song_text = normalized.strip().strip(".,!?")
                    svc_override = re.match(
                        r"^(?:play\s+|put on\s+)?(?P<q>.+?)\s+(?:on|in)\s+(?P<svc>youtube music|youtube|spotify)\s*$",
                        song_text,
                        flags=re.IGNORECASE,
                    )
                    if svc_override:
                        song_query = svc_override.group("q").strip()
                        svc_key = svc_override.group("svc").strip().lower().replace(" ", "_")
                        target_intent = f"media_play_{svc_key}"
                        slot_params: dict[str, Any] = {"query": song_query, "service": svc_key}
                    elif saved_service in {"youtube", "youtube_music", "spotify"}:
                        target_intent = f"media_play_{saved_service}"
                        slot_params = {"query": song_text, "service": saved_service}
                    else:
                        target_intent = "media_play"
                        slot_params = {"query": song_text}
                    return _execute_intent(
                        IntentMatch(
                            intent=target_intent,
                            params=slot_params,
                            confidence=1.0,
                            matched_by="clarification",
                        ),
                        corrector,
                        state,
                        gate=gate,
                        verification=verification,
                        orchestrator=orchestrator,
                        raw_transcript=raw_text,
                        normalized_transcript=normalized,
                        planner=planner,
                        routine_manager=routine_manager,
                        audit_logger=audit_logger,
                    )

    # Pending media service choice ("YouTube or YouTube Music?") runs via Orchestrator gate.
    if orchestrator is not None:
        media_agent = orchestrator.find_agent("media_play")
        if isinstance(media_agent, MediaAgent) and media_agent.has_pending_play_choice():
            answer_clean = normalized.strip().strip(".,!?").lower()
            if answer_clean in _DENY_WORDS:
                media_agent.clear_pending_play_choice()
                return NluOutcome(
                    response_text="Okay, cancelled.",
                    handled=True,
                    intent="media_play_cancelled",
                )
            resolved_choice = media_agent.resolve_pending_service_choice(normalized)
            if resolved_choice is not None:
                svc_key, pending_query = resolved_choice
                target_intent = f"media_play_{svc_key}"
                return _execute_intent(
                    IntentMatch(
                        intent=target_intent,
                        params={"query": pending_query, "service": svc_key},
                        confidence=1.0,
                        matched_by="clarification",
                    ),
                    corrector,
                    state,
                    gate=gate,
                    verification=verification,
                    orchestrator=orchestrator,
                    raw_transcript=raw_text,
                    normalized_transcript=normalized,
                    planner=planner,
                    routine_manager=routine_manager,
                    audit_logger=audit_logger,
                )
            media_agent.clear_pending_play_choice()

    # Medium-risk forget confirmation handled before general routing while speaker verified.
    if orchestrator is not None:
        knowledge_agent = orchestrator.find_agent("knowledge_forget")
        if isinstance(knowledge_agent, KnowledgeAgent) and knowledge_agent.has_pending_confirmation():
            answer = normalized.strip().strip(".,!?").lower()
            if answer in _CONFIRM_WORDS:
                return _execute_intent(
                    IntentMatch(
                        intent="knowledge_forget",
                        params={"confirmed": True},
                        confidence=1.0,
                        matched_by="confirmation",
                    ),
                    corrector,
                    state,
                    gate=gate,
                    verification=verification,
                    orchestrator=orchestrator,
                    raw_transcript=raw_text,
                    normalized_transcript=normalized,
                    planner=planner,
                    routine_manager=routine_manager,
                    audit_logger=audit_logger,
                )
            if answer in _DENY_WORDS:
                knowledge_agent.clear_pending_confirmation()
                return NluOutcome(
                    response_text="Okay, I won't forget that.",
                    handled=True,
                    intent="knowledge_forget_cancelled",
                )

    if state.pending_plan is not None and orchestrator is not None and planner is not None:
        answer = normalized.strip().strip(".,!?").lower()
        pending_plan = state.pending_plan
        state.pending_plan = None
        if answer in _CONFIRM_WORDS:
            eff_ver = _default_verification(verification)
            exec_res = planner.execute_plan(
                pending_plan.plan,
                orchestrator,
                eff_ver,
                start_index=pending_plan.next_index,
                audit_logger=audit_logger,
            )
            state.pending_plan = exec_res.pending_continuation
            return NluOutcome(response_text=exec_res.message, handled=True, intent="plan_resume")
        if answer in _DENY_WORDS:
            if audit_logger is not None:
                audit_logger.log(
                    score=verification.score if verification is not None else None,
                    intent="plan",
                    result="plan_aborted_by_user",
                )
            return NluOutcome(response_text="Okay, stopped the remaining steps.", handled=True, intent="plan_abort")

    if state.pending_clarification is not None:
        answer = normalized.strip().strip(".,!?").lower()
        pending = state.pending_clarification
        pending_raw = state.pending_raw_transcript or raw_text
        state.pending_clarification = None
        state.pending_raw_transcript = None
        if answer in _CONFIRM_WORDS:
            return _execute_intent(
                pending,
                corrector,
                state,
                gate=gate,
                verification=verification,
                orchestrator=orchestrator,
                raw_transcript=pending_raw,
                normalized_transcript=normalized,
                planner=planner,
                routine_manager=routine_manager,
                audit_logger=audit_logger,
            )
        if answer in _DENY_WORDS:
            kb.log_unmatched(raw_transcript=pending_raw, normalized_transcript=pending_raw)
            return NluOutcome(response_text="Okay, skipped.", handled=True, intent="clarify_denied")
        override = _CLARIFY_OVERRIDE_RE.match(normalized)
        if override:
            normalized = corrector.correct(override.group(1))

    top_match = router.match(normalized)
    needs_open_app_resplit = (
        top_match is not None
        and top_match.intent == "system_open_app"
        and bool(
            re.search(
                r"\b(?:and|then|search)\b",
                str(top_match.params.get("app", "")),
                flags=re.IGNORECASE,
            )
        )
    )
    # Multi-step utterance planning (unless top-level dry-run / routine / correction / learn).
    if (
        orchestrator is not None
        and (top_match is None or top_match.intent not in {"plan_dry_run", "vocab_correct_previous", "vocab_learn_spelled_word"})
        and (len(split_command_clauses(normalized, router=router)) > 1 or needs_open_app_resplit)
    ):
        active_planner = planner or Planner(
            router=router,
            registry=orchestrator.registry,
            routine_manager=routine_manager,
        )
        plan = active_planner.build_plan(normalized, source="voice")
        if plan.steps:
            for step in plan.steps:
                if step.intent == "system_open_app":
                    edge_outcome = _maybe_handle_open_app_edge(
                        str(step.params.get("app", "")),
                        IntentMatch(
                            intent=step.intent,
                            params=dict(step.params),
                            confidence=step.confidence,
                            matched_by=step.matched_by,
                        ),
                        corrector,
                        state,
                        gate=gate,
                        verification=verification,
                        orchestrator=orchestrator,
                        raw_transcript=raw_text,
                        normalized_transcript=normalized,
                        planner=planner,
                        routine_manager=routine_manager,
                        audit_logger=audit_logger,
                    )
                    if edge_outcome is not None:
                        return edge_outcome
            exec_res = active_planner.execute_plan(
                plan,
                orchestrator,
                _default_verification(verification),
                audit_logger=audit_logger,
            )
            state.pending_plan = exec_res.pending_continuation
            if exec_res.executed_steps:
                last_step = exec_res.executed_steps[-1]
                last_res = exec_res.step_results[-1]
                step_entities = dict(last_step.params)
                if isinstance(last_res.data, dict):
                    if "service" in last_res.data and "service" not in step_entities:
                        step_entities["service"] = last_res.data["service"]
                    cands = last_res.data.get("media_session_candidates")
                    if isinstance(cands, tuple) and cands:
                        state.context_memory.set_media_session(
                            service=str(last_res.data.get("service", "youtube")),
                            query=str(last_res.data.get("query", "")),
                            candidates=cands,
                            current_index=int(last_res.data.get("media_session_index", 0)),
                        )
                state.context_memory.record_turn(
                    raw_text=raw_text,
                    normalized_text=last_step.raw_clause,
                    intent=last_step.intent,
                    entities=step_entities,
                    result_message=last_res.message,
                    success=last_res.success,
                )
            return NluOutcome(response_text=exec_res.message, handled=True, intent="plan")

    match = top_match
    if match is None:
        kb.log_unmatched(raw_transcript=raw_text, normalized_transcript=normalized)
        state.last_raw_transcript = without_wake or raw_text
        return NluOutcome(
            response_text=(normalized or raw_text),
            handled=False,
            intent="unmatched",
        )

    if match.needs_clarification:
        state.last_raw_transcript = without_wake or raw_text
        if match.missing_slot_prompt:
            state.pending_missing_slot = PendingMissingSlot(
                match=match,
                raw_transcript=raw_text,
                expires_at=time.monotonic() + PENDING_SLOT_TTL_SECONDS,
            )
            return NluOutcome(
                response_text=match.missing_slot_prompt,
                handled=True,
                intent=match.intent,
            )
        suggestion = match.suggested_phrase or match.intent.replace("_", " ")
        state.pending_clarification = match
        state.pending_raw_transcript = raw_text
        return NluOutcome(
            response_text=f"Did you mean {suggestion}?",
            handled=True,
            intent=match.intent,
        )

    if match.intent == "system_open_app":
        edge_outcome = _maybe_handle_open_app_edge(
            str(match.params.get("app", "")),
            match,
            corrector,
            state,
            gate=gate,
            verification=verification,
            orchestrator=orchestrator,
            raw_transcript=raw_text,
            normalized_transcript=normalized,
            planner=planner,
            routine_manager=routine_manager,
            audit_logger=audit_logger,
        )
        if edge_outcome is not None:
            return edge_outcome

    active_planner = planner
    if active_planner is None and orchestrator is not None and match.intent in {"plan_dry_run", "routine_run"}:
        active_planner = Planner(
            router=router,
            registry=orchestrator.registry,
            routine_manager=routine_manager,
        )

    return _execute_intent(
        match,
        corrector,
        state,
        gate=gate,
        verification=verification,
        orchestrator=orchestrator,
        raw_transcript=raw_text,
        normalized_transcript=normalized,
        planner=active_planner,
        routine_manager=routine_manager,
        audit_logger=audit_logger,
    )


def _emit_and_speak(
    cfg: AppConfig,
    result: TranscriptionResult,
    duration_s: float,
    peak_amp: float,
    tts: TTSEngine,
    corrector: VocabularyCorrector | None = None,
    router: IntentRouter | None = None,
    kb: KnowledgeBase | None = None,
    state: SessionState | None = None,
    stop_event: threading.Event | None = None,
    speaker_score: float | None = None,
    audit_logger: AuditLogger | None = None,
    gate: PermissionGate | None = None,
    verification: VerificationResult | None = None,
    orchestrator: Orchestrator | None = None,
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
) -> str:
    """Log diagnostics, run NLU/KB/audit, and speak the final response (or exit)."""
    print(f"[Swiby] Audio: duration={duration_s:.2f}s, peak={peak_amp:.4f}")
    lang_display = result.language or "unknown"
    prob_display = (
        f"{result.language_probability:.2%}"
        if result.language_probability is not None
        else "n/a"
    )
    avg_lp_str = f"{result.avg_logprob:.3f}" if result.avg_logprob is not None else "n/a"
    no_sp_str = f"{result.no_speech_prob:.3f}" if result.no_speech_prob is not None else "n/a"
    print(f"[Swiby] Language: {lang_display} (prob={prob_display})")

    if not result.text:
        logger.debug(
            "Empty transcript metrics: lang=%s prob=%s avg_logprob=%s no_speech_prob=%s",
            lang_display,
            prob_display,
            avg_lp_str,
            no_sp_str,
        )
        print("[Swiby] Could not transcribe speech.")
        if audit_logger is not None:
            audit_logger.log(score=speaker_score, intent="none", result="empty_transcript")
        return ""

    logger.info(
        "Transcript stats: text=%r lang=%s prob=%s avg_logprob=%s no_speech_prob=%s",
        result.text,
        lang_display,
        prob_display,
        avg_lp_str,
        no_sp_str,
    )
    print(f"[Swiby] Transcript: {result.text}")

    should_exit = False
    intent_name = "echo"
    audit_result = "ok"
    if corrector is not None and router is not None and kb is not None:
        active_state = state if state is not None else SessionState()
        outcome = _handle_nlu(
            result.text,
            corrector,
            router,
            kb,
            active_state,
            gate=gate,
            verification=verification,
            orchestrator=orchestrator,
            planner=planner,
            routine_manager=routine_manager,
            audit_logger=audit_logger,
        )
        response_text = outcome.response_text
        should_exit = outcome.should_exit
        intent_name = outcome.intent
        active_state.last_intent = intent_name
        audit_result = "handled" if outcome.handled else "unmatched"
        if outcome.handled and outcome.intent != "wake_only" and response_text:
            print(f"[Swiby] {response_text}")
    else:
        response_text = result.text

    if audit_logger is not None:
        audit_logger.log(score=speaker_score, intent=intent_name, result=audit_result)

    if intent_name == "wake_only":
        return ""

    if should_exit:
        if cfg.nlu.speak_on_exit:
            tts.speak(response_text)
        if stop_event is not None:
            stop_event.set()
        return response_text

    tts.speak(response_text)
    return response_text


def _process_audio(
    cfg: AppConfig,
    audio: np.ndarray | None,
    stt: WhisperSTT,
    tts: TTSEngine,
    corrector: VocabularyCorrector | None = None,
    router: IntentRouter | None = None,
    kb: KnowledgeBase | None = None,
    state: SessionState | None = None,
    stop_event: threading.Event | None = None,
    speaker_verifier: SpeakerVerifier | None = None,
    audit_logger: AuditLogger | None = None,
    lockout_manager: LockoutManager | None = None,
    gate: PermissionGate | None = None,
    orchestrator: Orchestrator | None = None,
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
) -> str:
    """Verify speaker, transcribe audio, wipe raw buffer, run NLU/KB, and speak."""
    if state is not None:
        state.last_intent = ""
    speaker_score: float | None = None
    verification: VerificationResult | None = None
    try:
        if audio is None or audio.size == 0:
            print("[Swiby] No speech detected.")
            return ""

        audio = remove_low_freq_rumble(audio, sample_rate=cfg.audio.sample_rate)
        audio = normalize_audio(
            audio,
            target_peak=cfg.audio.normalize_target_peak,
            max_gain=cfg.audio.normalize_max_gain,
        )
        if speaker_verifier is not None:
            if lockout_manager is not None and lockout_manager.is_in_cooldown():
                logger.info(
                    "Ignored utterance during lockout cooldown (%.1fs remaining).",
                    lockout_manager.cooldown_remaining_s(),
                )
                return ""
            verification = speaker_verifier.verify(audio)
            speaker_score = verification.score
            if not verification.verified:
                reason = (
                    "denied_below_threshold"
                    if verification.enrolled
                    else "denied_not_enrolled"
                )
                if audit_logger is not None:
                    audit_logger.log(
                        score=verification.score,
                        intent="speaker_verify",
                        result=reason,
                    )
                logger.info(
                    "Ignored utterance below speaker threshold (score=%.4f < %.4f)",
                    verification.score,
                    verification.threshold,
                )
                if (
                    lockout_manager is not None
                    and verification.enrolled
                    and lockout_manager.record_failure()
                ):
                    if lockout_manager.is_locked_out:
                        if audit_logger is not None:
                            audit_logger.log(
                                score=verification.score,
                                intent="speaker_verify",
                                result="lockout_triggered",
                            )
                    elif lockout_manager.is_in_cooldown():
                        remaining_s = int(round(lockout_manager.cooldown_remaining_s()))
                        if audit_logger is not None:
                            audit_logger.log(
                                score=verification.score,
                                intent="speaker_verify",
                                result=f"cooldown_{remaining_s}s",
                            )
                        logger.warning(
                            "Speaker verification cooldown active for %ds (tier %d).",
                            remaining_s,
                            lockout_manager.cooldown_tier,
                        )
                return ""
            if lockout_manager is not None:
                lockout_manager.record_success()

        duration_s = audio.size / cfg.audio.sample_rate
        peak_amp = float(np.max(np.abs(audio)))

        if cfg.debug.save_last_wav:
            save_wav_pcm16(cfg.debug.last_wav_path, audio, cfg.audio.sample_rate)
            print(f"[Swiby] Saved debug audio to {cfg.debug.last_wav_path}")

        result = stt.transcribe_with_info(audio)
    finally:
        # Hard security rule #6: never store raw audio; wipe buffer after STT.
        if cfg.security.delete_audio_after_stt:
            clear_audio_buffer(audio)
        audio = None

    return _emit_and_speak(
        cfg,
        result,
        duration_s,
        peak_amp,
        tts,
        corrector=corrector,
        router=router,
        kb=kb,
        state=state,
        stop_event=stop_event,
        speaker_score=speaker_score,
        audit_logger=audit_logger,
        gate=gate,
        verification=verification,
        orchestrator=orchestrator,
        planner=planner,
        routine_manager=routine_manager,
    )


def run_once(
    cfg: AppConfig,
    vad: SileroVAD,
    stt: WhisperSTT,
    tts: TTSEngine,
    corrector: VocabularyCorrector | None = None,
    router: IntentRouter | None = None,
    kb: KnowledgeBase | None = None,
    state: SessionState | None = None,
    stop_event: threading.Event | None = None,
    speaker_verifier: SpeakerVerifier | None = None,
    audit_logger: AuditLogger | None = None,
    lockout_manager: LockoutManager | None = None,
    gate: PermissionGate | None = None,
    orchestrator: Orchestrator | None = None,
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
    capture: AudioCapture | None = None,
    pre_roll: np.ndarray | None = None,
) -> str:
    """Capture one spoken utterance, verify speaker, transcribe, wipe audio, and speak."""
    print("[Swiby] Listening... speak now.")
    if capture is None:
        with AudioCapture(cfg.audio) as local_capture:
            if pre_roll is not None:
                audio = vad.record_utterance(local_capture, initial_audio=pre_roll)
            else:
                audio = vad.record_utterance(local_capture)
    else:
        pulled_pre_roll = (
            pre_roll
            if pre_roll is not None
            else capture.get_pre_roll(cfg.audio.pre_roll_seconds)
        )
        try:
            if pulled_pre_roll is not None:
                audio = vad.record_utterance(capture, initial_audio=pulled_pre_roll)
            else:
                audio = vad.record_utterance(capture)
        finally:
            if pre_roll is None:
                clear_audio_buffer(pulled_pre_roll)
    return _process_audio(
        cfg,
        audio,
        stt,
        tts,
        corrector=corrector,
        router=router,
        kb=kb,
        state=state,
        stop_event=stop_event,
        speaker_verifier=speaker_verifier,
        audit_logger=audit_logger,
        lockout_manager=lockout_manager,
        gate=gate,
        orchestrator=orchestrator,
        planner=planner,
        routine_manager=routine_manager,
    )


def handle_vad_stt_wake(
    cfg: AppConfig,
    outcome: WakeOutcome,
    vad: SileroVAD,
    stt: WhisperSTT,
    tts: TTSEngine,
    corrector: VocabularyCorrector,
    router: IntentRouter,
    kb: KnowledgeBase,
    state: SessionState,
    stop_event: threading.Event | None = None,
    speaker_verifier: SpeakerVerifier | None = None,
    audit_logger: AuditLogger | None = None,
    lockout_manager: LockoutManager | None = None,
    gate: PermissionGate | None = None,
    orchestrator: Orchestrator | None = None,
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
    capture: AudioCapture | None = None,
) -> str:
    """Process a VadSttWakeDetector outcome (command, wake-only, follow-up, or hotkey)."""
    if outcome.trigger == "lockout":
        return ""

    if outcome.trigger == "hotkey":
        hk_pre_roll = (
            capture.get_pre_roll(cfg.audio.pre_roll_seconds)
            if capture is not None
            else None
        )
        try:
            out = run_once(
                cfg,
                vad,
                stt,
                tts,
                corrector=corrector,
                router=router,
                kb=kb,
                state=state,
                stop_event=stop_event,
                speaker_verifier=speaker_verifier,
                audit_logger=audit_logger,
                lockout_manager=lockout_manager,
                gate=gate,
                orchestrator=orchestrator,
                planner=planner,
                routine_manager=routine_manager,
                capture=capture,
                pre_roll=hk_pre_roll,
            )
        finally:
            clear_audio_buffer(hk_pre_roll)
    elif outcome.result is None:
        return ""
    elif not outcome.remainder:
        print("[Swiby] Wake word heard. Listening for command...")
        tts.speak("Yes?")
        if capture is not None:
            capture.drain_pending(clear_ring=True)
        out = run_once(
            cfg,
            vad,
            stt,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
            stop_event=stop_event,
            speaker_verifier=speaker_verifier,
            audit_logger=audit_logger,
            lockout_manager=lockout_manager,
            gate=gate,
            orchestrator=orchestrator,
            planner=planner,
            routine_manager=routine_manager,
            capture=capture,
        )
    else:
        out = _emit_and_speak(
            cfg,
            outcome.result,
            outcome.duration_s or 0.0,
            outcome.peak_amp or 0.0,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
            stop_event=stop_event,
            speaker_score=outcome.speaker_score,
            audit_logger=audit_logger,
            gate=gate,
            verification=outcome.verification,
            orchestrator=orchestrator,
            planner=planner,
            routine_manager=routine_manager,
        )

    if cfg.nlu.followup_window_seconds > 0.0 and (stop_event is None or not stop_event.is_set()):
        state.followup_until = time.monotonic() + cfg.nlu.followup_window_seconds
    else:
        state.followup_until = None
    return out


def handle_lockout(
    lockout_manager: LockoutManager,
    audit_logger: AuditLogger | None = None,
    stop_event: threading.Event | None = None,
    prompt_fn: Callable[[str], str] = getpass.getpass,
) -> bool:
    """Block until the user enters the correct keyboard lockout password."""
    if not lockout_manager.is_locked_out:
        return True

    print(
        f"\n[Swiby] LOCKED OUT after {lockout_manager.consecutive_failures} "
        "consecutive failed speaker verifications."
    )
    if not lockout_manager.has_password():
        print(
            "[Swiby] No lockout password is set in keyring. "
            "Run '.\\.venv\\Scripts\\python.exe scripts\\enroll_speaker.py --set-secrets' "
            "to configure one."
        )
        if stop_event is not None:
            stop_event.set()
        return False

    while stop_event is None or not stop_event.is_set():
        try:
            entered = prompt_fn("[Swiby] Enter keyboard password to unlock: ")
        except (EOFError, KeyboardInterrupt):
            if stop_event is not None:
                stop_event.set()
            return False

        if lockout_manager.unlock_with_password(entered):
            print("[Swiby] Unlocked.")
            if audit_logger is not None:
                audit_logger.log(score=None, intent="lockout", result="unlocked")
            return True

        print("[Swiby] Incorrect password. Try again.")
        if audit_logger is not None:
            audit_logger.log(score=None, intent="lockout", result="unlock_failed")

    return False


def _create_wake_detector(cfg: AppConfig, config_path: Path) -> WakeDetector | None:
    """Initialize openWakeWord detector when configured, or return None."""
    if not cfg.wake.enabled or cfg.wake.backend != "openwakeword":
        return None
    try:
        return WakeDetector(
            cfg.wake,
            cfg.audio,
            project_root=config_path.resolve().parent.parent,
        )
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "openWakeWord detector unavailable (%s); falling back to push-to-talk.", exc
        )
        return None


def capture_post_wake_audio(
    vad: SileroVAD,
    capture: object,
    trigger: str,
    pre_roll: np.ndarray | None,
    should_abort: Callable[[], bool] | None = None,
    no_speech_timeout_s: float | None = None,
    pre_roll_seconds: float | None = None,
) -> np.ndarray | None:
    """Run Silero VAD only after a wake or hotkey trigger, preserving optional pre-roll."""
    pulled_ring: np.ndarray | None = None
    try:
        if trigger == "hotkey":
            if pre_roll is None and hasattr(capture, "get_pre_roll"):
                pulled_ring = capture.get_pre_roll(pre_roll_seconds)  # type: ignore[attr-defined]
            initial = pulled_ring
        else:
            initial = pre_roll
        return vad.record_utterance(
            capture,  # type: ignore[arg-type]
            should_abort=should_abort,
            no_speech_timeout_s=no_speech_timeout_s,
            initial_audio=initial,
        )
    finally:
        clear_audio_buffer(pre_roll)
        clear_audio_buffer(pulled_ring)


def handle_openwakeword_wake(
    cfg: AppConfig,
    trigger: str,
    audio: np.ndarray | None,
    vad: SileroVAD,
    stt: WhisperSTT,
    tts: TTSEngine,
    corrector: VocabularyCorrector,
    router: IntentRouter,
    kb: KnowledgeBase,
    state: SessionState,
    stop_event: threading.Event | None = None,
    speaker_verifier: SpeakerVerifier | None = None,
    audit_logger: AuditLogger | None = None,
    lockout_manager: LockoutManager | None = None,
    gate: PermissionGate | None = None,
    orchestrator: Orchestrator | None = None,
    planner: Planner | None = None,
    routine_manager: RoutineManager | None = None,
    capture: AudioCapture | None = None,
) -> str:
    """Process post-wake audio and prompt 'Yes?' for command when only wake word was heard."""
    if audio is not None and audio.size > 0:
        out = _process_audio(
            cfg,
            audio,
            stt,
            tts,
            corrector=corrector,
            router=router,
            kb=kb,
            state=state,
            stop_event=stop_event,
            speaker_verifier=speaker_verifier,
            audit_logger=audit_logger,
            lockout_manager=lockout_manager,
            gate=gate,
            orchestrator=orchestrator,
            planner=planner,
            routine_manager=routine_manager,
        )
        if state.last_intent != "wake_only":
            return out
    elif trigger == "hotkey":
        print("[Swiby] No speech detected.")
        return ""

    if stop_event is not None and stop_event.is_set():
        return ""
    print("[Swiby] Wake word heard. Listening for command...")
    tts.speak("Yes?")
    if capture is not None:
        capture.drain_pending(clear_ring=True)
    return run_once(
        cfg,
        vad,
        stt,
        tts,
        corrector=corrector,
        router=router,
        kb=kb,
        state=state,
        stop_event=stop_event,
        speaker_verifier=speaker_verifier,
        audit_logger=audit_logger,
        lockout_manager=lockout_manager,
        gate=gate,
        orchestrator=orchestrator,
        planner=planner,
        routine_manager=routine_manager,
        capture=capture,
    )


def _effective_audio_snapshot(
    cfg: AppConfig, *, refresh: bool
) -> AudioDeviceSnapshot:
    snap = get_default_devices(
        refresh=refresh and (cfg.audio.input_device is None or cfg.audio.output_device is None)
    )
    _, pref_name, pref_sr = select_preferred_input_device(cfg.audio)
    if pref_name is not None:
        return AudioDeviceSnapshot(
            input_name=pref_name,
            input_sample_rate=pref_sr,
            output_name=snap.output_name,
            output_sample_rate=snap.output_sample_rate,
        )
    return snap


def _adapt_audio_devices(
    cfg: AppConfig,
    tts: TTSEngine,
    previous: AudioDeviceSnapshot,
) -> AudioDeviceSnapshot:
    """Refresh PortAudio default devices and notify TTS when wired/wireless devices change."""
    if not cfg.audio.auto_adapt_devices:
        return previous
    snap = _effective_audio_snapshot(cfg, refresh=True)
    if snap.input_name != previous.input_name or snap.output_name != previous.output_name:
        print(
            f"[Swiby] Audio devices updated -> mic='{snap.input_name}', "
            f"speaker='{snap.output_name}'"
        )
        tts.refresh_output_device()
    return snap


def warn_if_threshold_unsafe(cfg: AppConfig) -> None:
    """Warn visibly at startup when speaker verification threshold is below 0.4."""
    if cfg.security.speaker_verification_enabled and cfg.security.speaker_threshold < 0.4:
        msg = (
            f"security.speaker_threshold={cfg.security.speaker_threshold:.2f} is below 0.40; "
            "run scripts/test_speaker_threshold.py to tune thresholds from evaluation clips."
        )
        logger.warning(msg)
        print(f"[Swiby] WARNING: {msg}")


def main(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Initialize Swiby pipeline with Swiby/Swee-bee/Dooby wake or openWakeWord + hotkey."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(config_path)

    print("[Swiby] Loading Silero VAD, faster-whisper, NLU, KB, Wake, Speaker ID, and TTS...")
    vad = SileroVAD(cfg.audio, cfg.vad)
    stt = WhisperSTT(cfg.stt)
    tts = create_tts(
        cfg.tts,
        output_device=cfg.audio.output_device,
        auto_adapt_devices=cfg.audio.auto_adapt_devices,
    )
    last_devices = _effective_audio_snapshot(cfg, refresh=False)
    corrector = VocabularyCorrector(cfg.nlu)
    router = IntentRouter(
        intents_path=cfg.nlu.intents_path,
        rapidfuzz_threshold=cfg.nlu.rapidfuzz_threshold,
        semantic_threshold=cfg.nlu.semantic_threshold,
        low_confidence_threshold=cfg.nlu.low_confidence_threshold,
        exit_phrases=cfg.nlu.exit_phrases,
        wake_variants=corrector.wake_variants,
        filler_words=cfg.nlu.filler_words,
        model_name=cfg.nlu.minilm_model_name,
        cache_dir=cfg.nlu.minilm_cache_dir,
    )
    state = SessionState(
        context_memory=ContextMemory(
            max_turns=cfg.orchestrator.max_context_turns,
            media_session_ttl_s=float(cfg.media.media_session_ttl_seconds),
        ),
        undo_stack=UndoStack(max_entries=cfg.orchestrator.max_undo_entries),
    )
    audit_logger = AuditLogger(cfg.security.audit_log_path)
    lockout_manager = LockoutManager(cfg.security)
    gate = PermissionGate(audit_logger=audit_logger, lockout_manager=lockout_manager)

    speaker_verifier: SpeakerVerifier | None = None
    if cfg.security.speaker_verification_enabled:
        warn_if_threshold_unsafe(cfg)
        speaker_verifier = SpeakerVerifier(cfg.security)
        speaker_verifier.warmup()
        if not speaker_verifier.has_voiceprint():
            print(
                "[Swiby] WARNING: No enrolled voiceprint found in keyring. "
                "Run '.\\.venv\\Scripts\\python.exe scripts\\enroll_speaker.py' first; "
                "utterances will be ignored until enrolled."
            )
        if not lockout_manager.has_password():
            print(
                "[Swiby] NOTICE: No lockout password configured in keyring. "
                "Run '.\\.venv\\Scripts\\python.exe scripts\\enroll_speaker.py --set-secrets' "
                "to enable keyboard unlock after failed attempts."
            )

    oww_detector = _create_wake_detector(cfg, config_path)
    vad_stt_detector = (
        VadSttWakeDetector(
            vad,
            stt,
            corrector,
            cfg.audio,
            debug_config=cfg.debug,
            router=router,
            speaker_verifier=speaker_verifier,
            audit_logger=audit_logger,
            lockout_manager=lockout_manager,
        )
        if cfg.wake.enabled and cfg.wake.backend == "vad_stt"
        else None
    )

    with KnowledgeBase.from_config(cfg.kb) as kb:
        tts_lock = threading.Lock()

        def _notify_alert(msg: str) -> None:
            print(f"[Swiby Alert] {msg}")
            try:
                with tts_lock:
                    tts.speak(msg)
            except Exception as exc:
                logger.warning("Alert TTS failed: %s", exc)

        system_agent = SystemAgent(cfg.system)
        router.set_known_apps(
            alias
            for app in system_agent.allowlist.apps.values()
            for alias in (app.key, *app.aliases)
        )
        knowledge_agent = KnowledgeAgent(kb, cfg.knowledge)
        media_agent = MediaAgent(
            cfg.media,
            kb=kb,
            context_memory=state.context_memory,
        )
        productivity_agent = ProductivityAgent(
            kb, cfg.productivity, notify_fn=_notify_alert
        )
        web_agent = WebAgent(cfg.web, kb)
        orchestrator = Orchestrator(
            [system_agent, media_agent, knowledge_agent, productivity_agent, web_agent],
            gate=gate,
            audit_logger=audit_logger,
            undo_stack=state.undo_stack,
            allow_retry=cfg.orchestrator.retry_on_verify_failure,
        )
        routine_manager = RoutineManager(cfg.orchestrator.routines_path)
        planner = Planner(
            router=router,
            registry=orchestrator.registry,
            routine_manager=routine_manager,
        )
        threading.Thread(
            target=router.warmup_semantic,
            name="minilm-warmup",
            daemon=True,
        ).start()
        print(f"[Swiby] Ready (TTS engine: {tts.name}).")
        print(
            f"[Swiby] Audio -> mic='{last_devices.input_name}', "
            f"speaker='{last_devices.output_name}'"
        )
        out_lower = (last_devices.output_name or "").lower()
        in_lower = (last_devices.input_name or "").lower()
        if any(k in out_lower for k in ("headphone", "headset", "buds", "earphone")) and not any(
            k in in_lower for k in ("headset", "hands-free", "jack mic", "external", "buds", "usb")
        ):
            print(
                "[Swiby] Note: Connected headphones expose output audio only in Windows "
                "(no headset mic active); using built-in mic."
            )
        mute_hint = (
            f" | {cfg.hotkey.hard_mute} hard-mute"
            if cfg.hotkey.hard_mute
            else ""
        )
        if vad_stt_detector is not None:
            print(
                "[Swiby] Say 'Swiby', 'Swee-bee', or 'Dooby' to wake "
                f"(or press {cfg.hotkey.push_to_talk} as push-to-talk{mute_hint}). Ctrl+C to exit."
            )
        elif oww_detector is not None:
            print(
                f"[Swiby] openWakeWord '{cfg.wake.model_path}' active "
                f"(threshold={oww_detector.threshold:.2f}, cooldown={cfg.wake.cooldown_seconds:.1f}s, "
                f"pre_roll={cfg.wake.pre_roll_seconds:.2f}s); "
                f"press {cfg.hotkey.push_to_talk} as push-to-talk fallback{mute_hint}. Ctrl+C to exit."
            )
        else:
            print(
                f"[Swiby] Push-to-talk active: press {cfg.hotkey.push_to_talk} to speak{mute_hint}. "
                "Ctrl+C to exit."
            )

        trigger_event = threading.Event()
        mute_event = threading.Event()
        busy_event = threading.Event()
        stop_event = threading.Event()

        def on_hotkey() -> None:
            if mute_event.is_set():
                print(
                    f"[Swiby] Mic is hard-muted; press {cfg.hotkey.hard_mute} to unmute."
                    if cfg.hotkey.hard_mute
                    else "[Swiby] Mic is hard-muted."
                )
                return
            trigger_event.set()

        def on_hard_mute() -> None:
            if mute_event.is_set():
                mute_event.clear()
                print("[Swiby] Hard-mute OFF (mic listening resumed).")
            else:
                mute_event.set()
                trigger_event.clear()
                print("[Swiby] Hard-mute ON (mic capture stopped).")

        capture = AudioCapture(cfg.audio)

        def on_idle_check() -> None:
            nonlocal last_devices
            change_reason = capture.check_device_change()
            if change_reason is not None:
                capture.reopen(change_reason)
                last_devices = _adapt_audio_devices(cfg, tts, last_devices)

        with PushToTalkListener(
            hotkey=cfg.hotkey.push_to_talk,
            on_trigger=on_hotkey,
            is_busy=busy_event.is_set,
            hard_mute_hotkey=cfg.hotkey.hard_mute,
            on_hard_mute=on_hard_mute,
        ):
            try:
                capture.start(reason="startup")
                while not stop_event.is_set():
                    if mute_event.is_set():
                        if capture.is_open:
                            capture.stop()
                        stop_event.wait(timeout=0.25)
                        continue
                    if not capture.is_open:
                        capture.start(reason="unmute")
                    if lockout_manager.is_locked_out:
                        if not handle_lockout(
                            lockout_manager,
                            audit_logger=audit_logger,
                            stop_event=stop_event,
                        ):
                            break
                        continue
                    cooldown_rem = lockout_manager.cooldown_remaining_s()
                    if cooldown_rem > 0.0:
                        stop_event.wait(timeout=min(0.5, cooldown_rem))
                        continue

                    if vad_stt_detector is not None:
                        try:
                            outcome = vad_stt_detector.wait_for_utterance(
                                capture,
                                stop_event,
                                hotkey_event=trigger_event,
                                followup_deadline=state.followup_until,
                                return_on_idle=False,
                                idle_timeout_s=(
                                    cfg.audio.device_check_interval_s
                                    if cfg.audio.auto_adapt_devices
                                    else None
                                ),
                                mute_event=mute_event,
                                on_idle=on_idle_check if cfg.audio.auto_adapt_devices else None,
                            )
                        except sd.PortAudioError as exc:
                            logger.warning("Audio device interrupted (%s); reopening...", exc)
                            time.sleep(0.5)
                            last_devices = _adapt_audio_devices(cfg, tts, last_devices)
                            capture.reopen(f"portaudio_error:{exc}")
                            continue
                        if outcome is None:
                            break
                        if outcome.trigger == "muted":
                            continue
                        if outcome.trigger == "lockout":
                            continue
                        busy_event.set()
                        try:
                            handle_vad_stt_wake(
                                cfg,
                                outcome,
                                vad,
                                stt,
                                tts,
                                corrector,
                                router,
                                kb,
                                state,
                                stop_event=stop_event,
                                speaker_verifier=speaker_verifier,
                                audit_logger=audit_logger,
                                lockout_manager=lockout_manager,
                                gate=gate,
                                orchestrator=orchestrator,
                                planner=planner,
                                routine_manager=routine_manager,
                                capture=capture,
                            )
                        finally:
                            capture.drain_pending(clear_ring=True)
                            busy_event.clear()
                    elif oww_detector is not None:
                        try:
                            wake_hit = oww_detector.wait_for_wake_with_preroll(
                                capture,
                                stop_event,
                                hotkey_event=trigger_event,
                                mute_event=mute_event,
                                on_idle=on_idle_check if cfg.audio.auto_adapt_devices else None,
                                idle_timeout_s=cfg.audio.device_check_interval_s,
                            )
                            if wake_hit is None:
                                break
                            trigger, pre_roll = wake_hit
                            if trigger == "muted":
                                clear_audio_buffer(pre_roll)
                                continue
                            busy_event.set()
                            print(f"[Swiby] Triggered ({trigger}). Listening... speak now.")
                            post_wake_timeout = (
                                None
                                if trigger == "hotkey"
                                else min(1.8, cfg.vad.no_speech_timeout_s)
                            )
                            audio = capture_post_wake_audio(
                                vad,
                                capture,
                                trigger,
                                pre_roll,
                                should_abort=lambda: stop_event.is_set() or mute_event.is_set(),
                                no_speech_timeout_s=post_wake_timeout,
                                pre_roll_seconds=cfg.audio.pre_roll_seconds,
                            )
                        except sd.PortAudioError as exc:
                            busy_event.clear()
                            logger.warning("Audio device interrupted (%s); reopening...", exc)
                            time.sleep(0.5)
                            last_devices = _adapt_audio_devices(cfg, tts, last_devices)
                            capture.reopen(f"portaudio_error:{exc}")
                            continue
                        try:
                            handle_openwakeword_wake(
                                cfg,
                                trigger,
                                audio,
                                vad,
                                stt,
                                tts,
                                corrector,
                                router,
                                kb,
                                state,
                                stop_event=stop_event,
                                speaker_verifier=speaker_verifier,
                                audit_logger=audit_logger,
                                lockout_manager=lockout_manager,
                                gate=gate,
                                orchestrator=orchestrator,
                                planner=planner,
                                routine_manager=routine_manager,
                                capture=capture,
                            )
                        finally:
                            capture.drain_pending(clear_ring=True)
                            busy_event.clear()
                    else:
                        if not trigger_event.wait(timeout=0.25):
                            on_idle_check()
                            continue
                        trigger_event.clear()
                        on_idle_check()
                        busy_event.set()
                        hk_pre_roll = capture.get_pre_roll(cfg.audio.pre_roll_seconds)
                        try:
                            run_once(
                                cfg,
                                vad,
                                stt,
                                tts,
                                corrector=corrector,
                                router=router,
                                kb=kb,
                                state=state,
                                stop_event=stop_event,
                                speaker_verifier=speaker_verifier,
                                audit_logger=audit_logger,
                                lockout_manager=lockout_manager,
                                gate=gate,
                                orchestrator=orchestrator,
                                planner=planner,
                                routine_manager=routine_manager,
                                capture=capture,
                                pre_roll=hk_pre_roll,
                            )
                        except sd.PortAudioError as exc:
                            logger.warning("Audio device interrupted (%s); reopening...", exc)
                            time.sleep(0.5)
                            last_devices = _adapt_audio_devices(cfg, tts, last_devices)
                            capture.reopen(f"portaudio_error:{exc}")
                        finally:
                            clear_audio_buffer(hk_pre_roll)
                            capture.drain_pending(clear_ring=True)
                            busy_event.clear()
                            if not stop_event.is_set():
                                print(f"[Swiby] Press {cfg.hotkey.push_to_talk} to speak.")
            except KeyboardInterrupt:
                stop_event.set()
                print("\n[Swiby] Shutting down.")
            finally:
                capture.stop()
                logger.debug(
                    "Audio capture closed (open_count=%d, reopen_count=%d).",
                    capture.open_count,
                    capture.reopen_count,
                )
                productivity_agent.shutdown(wait=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Swiby voice loop")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.yaml",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(args.config)
