"""Post-action verification and single-retry execution wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from orchestrator.base import AgentResult
from security.audit import AuditLogger


@dataclass(frozen=True)
class VerifyOutcome:
    """Result of executing an action with post-action verify() and optional retry."""

    result: AgentResult
    retried: bool
    verified: bool
    verify_message: str


def _log_verify(
    audit_logger: AuditLogger | None,
    score: float | None,
    intent: str,
    status: str,
) -> None:
    if audit_logger is not None:
        audit_logger.log(score=score, intent=intent, result=status)


def execute_with_verify(
    action_fn: Callable[[], AgentResult],
    *,
    allow_retry: bool = True,
    audit_logger: AuditLogger | None = None,
    score: float | None = None,
    intent: str = "",
) -> VerifyOutcome:
    """Execute action_fn, run verify_fn if provided, and retry once on verification failure."""
    result = action_fn()
    if not result.success:
        return VerifyOutcome(
            result=result,
            retried=False,
            verified=False,
            verify_message="action_failed",
        )

    if result.verify_fn is None:
        return VerifyOutcome(
            result=result,
            retried=False,
            verified=True,
            verify_message="no_verifier",
        )

    ok, reason = result.verify_fn(result)
    if ok:
        _log_verify(audit_logger, score, intent, "verify_passed")
        return VerifyOutcome(
            result=result,
            retried=False,
            verified=True,
            verify_message=reason,
        )

    _log_verify(audit_logger, score, intent, "verify_failed")
    non_retryable = bool(getattr(result, "data", {}).get("_non_retryable", False))
    if not allow_retry or non_retryable:
        return VerifyOutcome(
            result=AgentResult(
                success=False,
                message=f"{result.message} Verification failed: {reason}",
                data=result.data,
            ),
            retried=False,
            verified=False,
            verify_message=reason,
        )

    retry_result = action_fn()
    if not retry_result.success:
        _log_verify(audit_logger, score, intent, "retry_failed")
        return VerifyOutcome(
            result=retry_result,
            retried=True,
            verified=False,
            verify_message=retry_result.message,
        )

    if retry_result.verify_fn is None:
        _log_verify(audit_logger, score, intent, "retry_succeeded")
        return VerifyOutcome(
            result=retry_result,
            retried=True,
            verified=True,
            verify_message="no_verifier",
        )

    ok_retry, reason_retry = retry_result.verify_fn(retry_result)
    if ok_retry:
        _log_verify(audit_logger, score, intent, "retry_succeeded")
        return VerifyOutcome(
            result=retry_result,
            retried=True,
            verified=True,
            verify_message=reason_retry,
        )

    _log_verify(audit_logger, score, intent, "retry_failed")
    return VerifyOutcome(
        result=AgentResult(
            success=False,
            message=f"Could not verify action after retry: {reason_retry}",
            data=retry_result.data,
        ),
        retried=True,
        verified=False,
        verify_message=reason_retry,
    )
