"""Multi-step planning, per-step permission gating, dry-run preview, and prompt-injection isolation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable

from nlu.router import IntentRouter
from orchestrator.base import AgentContext, AgentResult, RiskLevel
from orchestrator.gate import Orchestrator
from orchestrator.registry import AgentRegistry
from orchestrator.routines import RoutineManager
from security.audit import AuditLogger
from security.speaker_id import VerificationResult

TRUSTED_COMMAND_SOURCES = frozenset({"voice", "routine"})
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*;\s*|\s+\band\s+then\b\s+|\s+\bthen\b\s+|\s*,\s*and\s+)",
    flags=re.IGNORECASE,
)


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


def split_command_clauses(command: str) -> list[str]:
    """Split a multi-step command on ';', 'and then', 'then', or ', and ' delimiters."""
    cleaned = command.strip()
    if not cleaned:
        return []
    parts = [part.strip(" ,.") for part in _CLAUSE_SPLIT_RE.split(cleaned) if part.strip(" ,.")]
    return parts if parts else [cleaned]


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

    def _build_steps_for_clauses(self, clauses: list[str]) -> tuple[tuple[PlanStep, ...], tuple[str, ...]]:
        steps: list[PlanStep] = []
        unmatched: list[str] = []
        for idx, clause in enumerate(clauses):
            match = self._router.match(clause)
            if match is None:
                unmatched.append(clause)
                continue
            agent = self._registry.find_for_intent(match.intent)
            agent_name = agent.name if agent is not None else "core"
            risk: RiskLevel = agent.risk_level_for(match.intent) if agent is not None else "low"
            steps.append(
                PlanStep(
                    index=idx,
                    raw_clause=clause,
                    intent=match.intent,
                    params=dict(match.params),
                    confidence=match.confidence,
                    agent_name=agent_name,
                    risk_level=risk,
                    matched_by=match.matched_by,
                )
            )
        return tuple(steps), tuple(unmatched)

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

        clauses = split_command_clauses(cleaned)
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
