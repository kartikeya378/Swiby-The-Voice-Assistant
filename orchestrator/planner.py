"""Multi-step planning, per-step permission gating, dry-run preview, and prompt-injection isolation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable

from nlu.corrector import (
    DEFAULT_FILLER_WORDS,
    clean_command_fillers_and_duplicates,
    is_bare_filler,
)
from nlu.router import IntentRouter
from orchestrator.base import AgentContext, AgentResult, RiskLevel
from orchestrator.gate import Orchestrator
from orchestrator.registry import AgentRegistry
from orchestrator.routines import RoutineManager
from security.audit import AuditLogger
from security.speaker_id import VerificationResult

TRUSTED_COMMAND_SOURCES = frozenset({"voice", "routine"})
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*;\s*|\s*,?\s*\band\s+then\b\s+|\s*,?\s*\bafter\s+that\b\s+|\s*,?\s*\bthen\b\s+|\s*,\s*\band\s+)",
    flags=re.IGNORECASE,
)
_SOFT_DELIM_RE = re.compile(r"\s+(?:and)\s+|\s*,\s+", flags=re.IGNORECASE)
_NON_SPLIT_AND_RE = re.compile(
    r"^(?:compare|what is the difference between|difference between|"
    r"advantages and disadvantages|pros and cons|benefits and drawbacks|"
    r"remember(?:\s+that)?|take a note|note that|write down|search my notes|"
    r"wikipedia|explain|research|fact[\s-]?check)\b",
    flags=re.IGNORECASE,
)
_COMMAND_START_RE = re.compile(
    r"^(?:open|launch|start|close|quit|stop|play|put on|pause|resume|next|skip|"
    r"previous|prev|search|find|locate|look up|set|turn|increase|raise|lower|"
    r"decrease|dim|mute|unmute|media|take|capture|save|lock|check|show|get|"
    r"list|read|remind|remember|forget|index|add|put|complete|finish|mark|"
    r"undo|revert|run|activate|enable)\b",
    flags=re.IGNORECASE,
)
_SCOPED_SEARCH_RE = re.compile(
    r"^(?:search(?:\s+for)?|find|look up)\s+(?P<query>.+?)$",
    flags=re.IGNORECASE,
)
_SCOPED_PLAY_RE = re.compile(
    r"^(?:play|put on)\s+(?P<query>.+?)$",
    flags=re.IGNORECASE,
)
_ALREADY_MEDIA_SERVICE_RE = re.compile(
    r"\s+(?:on|in)\s+(?:youtube(?:\s+music)?|spotify)$",
    flags=re.IGNORECASE,
)
_OPEN_APP_CORRUPT_TAIL_RE = re.compile(r"\b(?:and|then|search)\b", flags=re.IGNORECASE)
_FORCE_SPLIT_RE = re.compile(r"\s+(?:and\s+then|then|and)\s+", flags=re.IGNORECASE)


def _normalize_media_service_name(intent_or_app: str) -> str | None:
    low = intent_or_app.strip().lower()
    if low in {"youtube music", "media_play_youtube_music", "media_search_youtube_music"}:
        return "youtube_music"
    if low in {"youtube", "media_play_youtube", "media_search_youtube"}:
        return "youtube"
    if low in {"spotify", "media_play_spotify", "media_search_spotify"}:
        return "spotify"
    return None


@dataclass(frozen=True)
class UntrustedText:
    """Explicit wrapper marking data from files, web, KB, or OCR as non-executable."""

    source: str
    content: str


def assert_trusted_command_source(source: str) -> None:
    """Reject text originating from files, web, OCR, or other untrusted data sources."""
    if source not in TRUSTED_COMMAND_SOURCES:
        raise PermissionError(
            f"Untrusted text source '{source}' cannot be planned or executed as a command."
        )


def _can_split_on_and(
    left: str,
    right: str,
    router: IntentRouter | None,
    filler_words: tuple[str, ...] = DEFAULT_FILLER_WORDS,
) -> bool:
    """Split 'A and B' only when both halves form valid command clauses (not titles like 'Rock and Roll')."""
    if not left or not right:
        return False
    left_clean = clean_command_fillers_and_duplicates(left, filler_words)
    right_clean = clean_command_fillers_and_duplicates(right, filler_words)
    if is_bare_filler(left_clean, filler_words) or is_bare_filler(right_clean, filler_words):
        return False
    if not _COMMAND_START_RE.match(left_clean) or not _COMMAND_START_RE.match(right_clean):
        return False
    if router is None:
        return True
    m_left = router.match(left_clean)
    m_right = router.match(right_clean)
    return (
        m_left is not None
        and not m_left.needs_clarification
        and m_left.confidence >= 0.85
        and m_right is not None
        and not m_right.needs_clarification
        and m_right.confidence >= 0.85
    )


def _split_and_segments(
    segment: str,
    router: IntentRouter | None,
    filler_words: tuple[str, ...] = DEFAULT_FILLER_WORDS,
) -> list[str]:
    """Split a single segment on 'and' only when every split yields independent command clauses."""
    clean_seg = clean_command_fillers_and_duplicates(segment, filler_words)
    if not clean_seg or is_bare_filler(clean_seg, filler_words):
        return []
    if _NON_SPLIT_AND_RE.match(clean_seg):
        return [clean_seg]

    out: list[str] = []
    remaining = clean_seg
    while remaining:
        split_done = False
        for match in _SOFT_DELIM_RE.finditer(remaining):
            left = remaining[: match.start()].strip(" ,.")
            right = remaining[match.end() :].strip(" ,.")
            if _can_split_on_and(left, right, router, filler_words=filler_words):
                left_cleaned = clean_command_fillers_and_duplicates(left, filler_words)
                if left_cleaned and not is_bare_filler(left_cleaned, filler_words):
                    out.append(left_cleaned)
                remaining = clean_command_fillers_and_duplicates(right, filler_words)
                split_done = True
                break
        if not split_done:
            tail = clean_command_fillers_and_duplicates(remaining, filler_words)
            if tail and not is_bare_filler(tail, filler_words):
                out.append(tail)
            break
    return [part for part in out if part and not is_bare_filler(part, filler_words)]


def split_command_clauses(
    command: str,
    router: IntentRouter | None = None,
    filler_words: tuple[str, ...] | None = None,
) -> list[str]:
    """Strip configured leading fillers, then split on strong delimiters and verb-verified 'and'."""
    words = (
        tuple(filler_words)
        if filler_words is not None
        else tuple(getattr(router, "_filler_words", DEFAULT_FILLER_WORDS))
    )
    cleaned = clean_command_fillers_and_duplicates(command, words)
    if not cleaned or is_bare_filler(cleaned, words):
        return []
    coarse = [part.strip(" ,.") for part in _CLAUSE_SPLIT_RE.split(cleaned) if part.strip(" ,.")]
    if not coarse:
        coarse = [cleaned]
    clauses: list[str] = []
    for seg in coarse:
        clauses.extend(_split_and_segments(seg, router=router, filler_words=words))
    return clauses


@dataclass(frozen=True)
class PlanStep:
    """Single executable step inside an ExecutionPlan."""

    index: int
    raw_clause: str
    intent: str
    params: dict[str, Any]
    confidence: float
    agent_name: str
    risk_level: RiskLevel
    matched_by: str = "rule"


@dataclass(frozen=True)
class ExecutionPlan:
    """Ordered sequence of steps planned from a voice command or named routine."""

    raw_command: str
    steps: tuple[PlanStep, ...]
    source: str = "voice"
    routine_name: str | None = None
    unmatched_clauses: tuple[str, ...] = ()


@dataclass(frozen=True)
class PendingPlanContinuation:
    """Paused multi-step plan waiting for user confirmation to continue after a failure."""

    plan: ExecutionPlan
    next_index: int
    failed_step: PlanStep
    failure_reason: str


@dataclass(frozen=True)
class PlanExecutionResult:
    """Aggregate result of running or resuming an ExecutionPlan."""

    success: bool
    message: str
    step_results: tuple[AgentResult, ...]
    executed_steps: tuple[PlanStep, ...]
    pending_continuation: PendingPlanContinuation | None = None


class Planner:
    """Converts voice commands and routines into gated multi-step execution plans."""

    def __init__(
        self,
        router: IntentRouter,
        registry: AgentRegistry,
        routine_manager: RoutineManager | None = None,
    ) -> None:
        self._router = router
        self._registry = registry
        self._routines = routine_manager

    def _expand_open_app_clauses(self, clauses: list[str]) -> list[str]:
        """Safety net: re-split if an open-app clause swallowed 'and', 'then', or 'search'."""
        filler_words = tuple(getattr(self._router, "_filler_words", DEFAULT_FILLER_WORDS))
        expanded: list[str] = []
        for clause in clauses:
            cleaned = clean_command_fillers_and_duplicates(clause, filler_words)
            if not cleaned or is_bare_filler(cleaned, filler_words):
                continue
            hit = self._router.match(cleaned)
            if (
                hit is not None
                and hit.intent == "system_open_app"
                and _OPEN_APP_CORRUPT_TAIL_RE.search(str(hit.params.get("app", "")))
            ):
                parts = _FORCE_SPLIT_RE.split(cleaned, maxsplit=1)
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    left = clean_command_fillers_and_duplicates(parts[0], filler_words)
                    right = clean_command_fillers_and_duplicates(parts[1], filler_words)
                    if left and right and _COMMAND_START_RE.match(right):
                        expanded.append(left)
                        expanded.extend(
                            split_command_clauses(right, router=self._router, filler_words=filler_words)
                        )
                        continue
            expanded.append(cleaned)
        return expanded

    def _build_steps_for_clauses(self, clauses: list[str]) -> tuple[tuple[PlanStep, ...], tuple[str, ...]]:
        filler_words = tuple(getattr(self._router, "_filler_words", DEFAULT_FILLER_WORDS))
        expanded_clauses = self._expand_open_app_clauses(clauses)
        raw_steps: list[PlanStep] = []
        unmatched: list[str] = []
        active_media_service: str | None = None

        for clause in expanded_clauses:
            normalized_clause = clean_command_fillers_and_duplicates(clause, filler_words)
            if not normalized_clause or is_bare_filler(normalized_clause, filler_words):
                continue
            match_input = normalized_clause
            if active_media_service and not _ALREADY_MEDIA_SERVICE_RE.search(normalized_clause):
                search_hit = _SCOPED_SEARCH_RE.match(normalized_clause)
                play_hit = _SCOPED_PLAY_RE.match(normalized_clause)
                if search_hit:
                    match_input = f"search {search_hit.group('query').strip()} on {active_media_service}"
                elif play_hit:
                    q = play_hit.group("query").strip()
                    if q.lower() not in {"it", "that"}:
                        match_input = f"play {q} on {active_media_service}"

            match = self._router.match(match_input)
            if match is None:
                unmatched.append(clause)
                continue

            if match.intent == "system_open_app":
                app_name = str(match.params.get("app", "")).strip().lower()
                if "youtube music" in app_name:
                    active_media_service = "youtube music"
                elif "youtube" in app_name:
                    active_media_service = "youtube"
                elif "spotify" in app_name:
                    active_media_service = "spotify"
                else:
                    active_media_service = None

            agent = self._registry.find_for_intent(match.intent)
            agent_name = agent.name if agent is not None else "core"
            risk: RiskLevel = agent.risk_level_for(match.intent) if agent is not None else "low"
            raw_steps.append(
                PlanStep(
                    index=len(raw_steps),
                    raw_clause=normalized_clause,
                    intent=match.intent,
                    params=dict(match.params),
                    confidence=match.confidence,
                    agent_name=agent_name,
                    risk_level=risk,
                    matched_by=match.matched_by,
                )
            )

        # Merge redundant "open <media app>" + "search/play on <same app>" into one MediaAgent action.
        merged_steps: list[PlanStep] = []
        idx = 0
        while idx < len(raw_steps):
            current = raw_steps[idx]
            if idx + 1 < len(raw_steps) and current.intent == "system_open_app":
                open_svc = _normalize_media_service_name(str(current.params.get("app", "")))
                nxt = raw_steps[idx + 1]
                next_svc = _normalize_media_service_name(nxt.intent)
                if open_svc is not None and open_svc == next_svc:
                    merged_steps.append(
                        PlanStep(
                            index=len(merged_steps),
                            raw_clause=f"{current.raw_clause} -> {nxt.raw_clause}",
                            intent=nxt.intent,
                            params=dict(nxt.params),
                            confidence=nxt.confidence,
                            agent_name=nxt.agent_name,
                            risk_level=nxt.risk_level,
                            matched_by=nxt.matched_by,
                        )
                    )
                    idx += 2
                    continue
            merged_steps.append(
                PlanStep(
                    index=len(merged_steps),
                    raw_clause=current.raw_clause,
                    intent=current.intent,
                    params=dict(current.params),
                    confidence=current.confidence,
                    agent_name=current.agent_name,
                    risk_level=current.risk_level,
                    matched_by=current.matched_by,
                )
            )
            idx += 1

        return tuple(merged_steps), tuple(unmatched)

    def build_plan(self, command: str, source: str = "voice") -> ExecutionPlan:
        """Create an ExecutionPlan from a trusted voice transcript or routine definition."""
        assert_trusted_command_source(source)
        cleaned = command.strip()
        if not cleaned:
            return ExecutionPlan(raw_command=command, steps=(), source=source)

        top_match = self._router.match(cleaned)
        if top_match is not None and top_match.intent == "routine_run" and self._routines is not None:
            routine_query = str(top_match.params.get("routine", "")).strip()
            routine = self._routines.get_routine(routine_query)
            if routine is None:
                return ExecutionPlan(
                    raw_command=cleaned,
                    steps=(),
                    source="routine",
                    unmatched_clauses=(cleaned,),
                )
            steps, unmatched = self._build_steps_for_clauses(list(routine.steps))
            return ExecutionPlan(
                raw_command=cleaned,
                steps=steps,
                source="routine",
                routine_name=routine.name,
                unmatched_clauses=unmatched,
            )

        clauses = split_command_clauses(cleaned, router=self._router)
        steps, unmatched = self._build_steps_for_clauses(clauses)
        return ExecutionPlan(
            raw_command=cleaned,
            steps=steps,
            source=source,
            unmatched_clauses=unmatched,
        )

    def format_dry_run(
        self,
        command: str,
        audit_logger: AuditLogger | None = None,
        score: float | None = None,
    ) -> str:
        """Return a readable preview of plan steps and risk tiers without executing."""
        plan = self.build_plan(command, source="voice")
        if audit_logger is not None:
            audit_logger.log(
                score=score,
                intent="plan_dry_run",
                result=f"steps={len(plan.steps)},unmatched={len(plan.unmatched_clauses)}",
            )

        if not plan.steps and plan.unmatched_clauses:
            return (
                f"Dry-run: I could not map '{', '.join(plan.unmatched_clauses)}' to any allowed action."
            )
        if not plan.steps:
            return "Dry-run: nothing to execute."

        header = (
            f"Dry-run for routine '{plan.routine_name}' ({len(plan.steps)} step(s)):"
            if plan.routine_name
            else f"Dry-run plan ({len(plan.steps)} step(s)):"
        )
        parts = [
            f"{i + 1}. {s.raw_clause} -> {s.intent} (agent={s.agent_name}, risk={s.risk_level})"
            for i, s in enumerate(plan.steps)
        ]
        if plan.unmatched_clauses:
            parts.append(f"Unmatched: {', '.join(plan.unmatched_clauses)}")
        return f"{header} " + "; ".join(parts) + "."

    def execute_plan(
        self,
        plan: ExecutionPlan,
        orchestrator: Orchestrator,
        verification: VerificationResult,
        *,
        start_index: int = 0,
        audit_logger: AuditLogger | None = None,
        core_step_fn: Callable[[PlanStep], AgentResult | None] | None = None,
    ) -> PlanExecutionResult:
        """Run each step sequentially through PermissionGate and stop on failure."""
        if not plan.steps:
            msg = (
                f"Could not plan command: {', '.join(plan.unmatched_clauses)}."
                if plan.unmatched_clauses
                else "No executable steps found."
            )
            if audit_logger is not None:
                audit_logger.log(score=verification.score, intent="plan", result="plan_empty")
            return PlanExecutionResult(
                success=False,
                message=msg,
                step_results=(),
                executed_steps=(),
            )

        if audit_logger is not None:
            tag = "plan_resumed" if start_index > 0 else "plan_started"
            label = f"{tag}:{plan.routine_name or 'steps'}_{len(plan.steps)}"
            audit_logger.log(score=verification.score, intent="plan", result=label)

        results: list[AgentResult] = []
        executed: list[PlanStep] = []

        for idx in range(start_index, len(plan.steps)):
            step = plan.steps[idx]
            if audit_logger is not None:
                audit_logger.log(
                    score=verification.score,
                    intent=f"plan_step:{step.intent}",
                    result=f"step_{idx + 1}_of_{len(plan.steps)}_risk_{step.risk_level}",
                )

            ctx = AgentContext(
                speaker_score=verification.score,
                high_confidence=verification.high_confidence,
                raw_transcript=step.raw_clause,
                normalized_transcript=step.raw_clause,
                intent=step.intent,
            )
            step_res = orchestrator.dispatch(step.intent, step.params, ctx, verification)
            if step_res is None and core_step_fn is not None:
                step_res = core_step_fn(step)
            if step_res is None:
                step_res = AgentResult(
                    success=False,
                    message=f"No agent available for intent '{step.intent}'.",
                )

            results.append(step_res)
            executed.append(step)

            if not step_res.success:
                has_remaining = idx + 1 < len(plan.steps)
                if has_remaining:
                    if audit_logger is not None:
                        audit_logger.log(
                            score=verification.score,
                            intent="plan",
                            result=f"plan_paused_at_step_{idx + 1}",
                        )
                    pending = PendingPlanContinuation(
                        plan=plan,
                        next_index=idx + 1,
                        failed_step=step,
                        failure_reason=step_res.message,
                    )
                    return PlanExecutionResult(
                        success=False,
                        message=(
                            f"Step {idx + 1} ({step.raw_clause}) failed: {step_res.message} "
                            "Should I continue with the remaining steps?"
                        ),
                        step_results=tuple(results),
                        executed_steps=tuple(executed),
                        pending_continuation=pending,
                    )
                if audit_logger is not None:
                    audit_logger.log(
                        score=verification.score,
                        intent="plan",
                        result=f"plan_failed_at_step_{idx + 1}",
                    )
                return PlanExecutionResult(
                    success=False,
                    message=step_res.message,
                    step_results=tuple(results),
                    executed_steps=tuple(executed),
                )

        if audit_logger is not None:
            audit_logger.log(
                score=verification.score,
                intent="plan",
                result=f"plan_completed_{len(executed)}",
            )
        combined = " ".join(r.message for r in results if r.message)
        return PlanExecutionResult(
            success=True,
            message=combined or "Done.",
            step_results=tuple(results),
            executed_steps=tuple(executed),
        )
