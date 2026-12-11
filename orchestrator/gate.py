"""Permission gate and agent orchestrator enforcing Swiby risk tiers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import getpass
from typing import Any, Callable, Sequence

from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel
from orchestrator.registry import AgentRegistry
from orchestrator.undo import UndoStack
from orchestrator.verify import execute_with_verify
from security.audit import AuditLogger
from security.lockout import LockoutManager
from security.speaker_id import VerificationResult


@dataclass(frozen=True)
class GateDecision:
    """Result of evaluating a risk tier against speaker verification and confirmation."""

    allowed: bool
    reason: str


def _default_keyboard_pin_prompt(intent: str) -> str:
    return getpass.getpass(f"[Swiby] Enter keyboard PIN/challenge for '{intent}': ")


class PermissionGate:
    """Enforces low / medium / high risk tiers and logs every decision."""

    def __init__(
        self,
        audit_logger: AuditLogger | None = None,
        lockout_manager: LockoutManager | None = None,
        spoken_confirm: Callable[[str], bool] | None = None,
        keyboard_pin_prompt: Callable[[str], str] | None = None,
    ) -> None:
        self._audit = audit_logger
        self._lockout = lockout_manager
        self._spoken_confirm = spoken_confirm
        self._keyboard_pin_prompt = (
            keyboard_pin_prompt if keyboard_pin_prompt is not None else _default_keyboard_pin_prompt
        )

    def _log(self, score: float | None, intent: str, result: str) -> None:
        if self._audit is not None:
            self._audit.log(score=score, intent=intent, result=result)

    def authorize(
        self,
        intent: str,
        risk_level: RiskLevel,
        verification: VerificationResult,
    ) -> GateDecision:
        """Evaluate whether the verified speaker meets the required risk tier."""
        if not verification.verified:
            self._log(verification.score, intent, "denied_speaker")
            return GateDecision(allowed=False, reason="Speaker verification failed.")

        if risk_level == "low":
            self._log(verification.score, intent, "allowed_low")
            return GateDecision(allowed=True, reason="ok")

        if risk_level == "medium":
            if not verification.high_confidence:
                self._log(verification.score, intent, "denied_low_confidence")
                return GateDecision(
                    allowed=False,
                    reason="High-confidence voice match required for this command.",
                )
            self._log(verification.score, intent, "allowed_medium")
            return GateDecision(allowed=True, reason="ok")

        if risk_level == "high":
            if self._spoken_confirm is None or not self._spoken_confirm(intent):
                self._log(verification.score, intent, "denied_spoken_confirmation")
                return GateDecision(
                    allowed=False,
                    reason="Spoken confirmation was not granted.",
                )
            if self._lockout is None or not self._lockout.has_pin():
                self._log(verification.score, intent, "denied_no_pin_configured")
                return GateDecision(
                    allowed=False,
                    reason="No high-risk PIN configured in OS keyring.",
                )
            entered = self._keyboard_pin_prompt(intent)
            if not self._lockout.verify_pin(entered):
                self._log(verification.score, intent, "denied_invalid_pin")
                return GateDecision(allowed=False, reason="Invalid keyboard PIN.")
            self._log(verification.score, intent, "allowed_high")
            return GateDecision(allowed=True, reason="ok")

        self._log(verification.score, intent, "denied_unknown_risk")
        return GateDecision(allowed=False, reason=f"Unknown risk level: {risk_level}")


class Orchestrator:
    """Routes matched intents through AgentRegistry, PermissionGate, verify/retry, and UndoStack."""

    def __init__(
        self,
        agents: AgentRegistry | Sequence[Agent],
        gate: PermissionGate,
        audit_logger: AuditLogger | None = None,
        undo_stack: UndoStack | None = None,
        allow_retry: bool = True,
    ) -> None:
        self._registry = agents if isinstance(agents, AgentRegistry) else AgentRegistry(agents)
        self._gate = gate
        self._audit = audit_logger
        self._undo_stack = undo_stack
        self._allow_retry = allow_retry

    @property
    def registry(self) -> AgentRegistry:
        """Underlying AgentRegistry instance."""
        return self._registry

    @property
    def undo_stack(self) -> UndoStack | None:
        """Optional UndoStack capturing reversible agent actions."""
        return self._undo_stack

    def find_agent(self, intent: str) -> Agent | None:
        """Return the first registered agent capable of handling intent."""
        return self._registry.find_for_intent(intent)

    def dispatch(
        self,
        intent: str,
        params: dict[str, Any],
        context: AgentContext,
        verification: VerificationResult,
    ) -> AgentResult | None:
        """Authorize via PermissionGate, execute with verify/retry, push undo, and audit."""
        agent = self.find_agent(intent)
        if agent is None:
            return None

        risk_level = agent.risk_level_for(intent)
        decision = self._gate.authorize(intent, risk_level, verification)
        if not decision.allowed:
            return AgentResult(success=False, message=decision.reason)

        effective_context = context if context.intent == intent else replace(context, intent=intent)
        effective_allow_retry = self._allow_retry and bool(getattr(agent, "retryable", True))
        outcome = execute_with_verify(
            lambda: agent.run(params, effective_context),
            allow_retry=effective_allow_retry,
            audit_logger=self._audit,
            score=verification.score,
            intent=intent,
        )
        result = outcome.result
        if (
            result.success
            and result.undo_fn is not None
            and self._undo_stack is not None
            and not bool(getattr(agent, "read_only", False))
        ):
            self._undo_stack.push(
                description=f"{intent}: {result.message}",
                intent=intent,
                undo_fn=result.undo_fn,
            )

        if self._audit is not None:
            audit_reason = (
                result.data.get("_audit_result")
                if isinstance(result.data, dict)
                else None
            )
            self._audit.log(
                score=verification.score,
                intent=intent,
                result=(
                    "executed"
                    if result.success
                    else (str(audit_reason) if audit_reason else "agent_failed")
                ),
            )
        return result
