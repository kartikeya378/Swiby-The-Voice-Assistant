"""Base Agent interface and result/context types required by Swiby rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

RiskLevel = Literal["low", "medium", "high"]
VerifyCallback = Callable[["AgentResult"], tuple[bool, str]]
UndoCallback = Callable[[], "AgentResult"]


@dataclass(frozen=True)
class AgentContext:
    """Execution context passed to an agent after speaker verification."""

    speaker_score: float | None
    high_confidence: bool
    raw_transcript: str
    normalized_transcript: str
    intent: str = ""


@dataclass(frozen=True)
class AgentResult:
    """Structured result returned by every Swiby agent."""

    success: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    verify_fn: VerifyCallback | None = None
    undo_fn: UndoCallback | None = None


class Agent(ABC):
    """Base interface that all Swiby agents must implement."""

    name: str
    intents: tuple[str, ...]
    risk_level: RiskLevel
    read_only: bool = False
    retryable: bool = True

    def can_handle(self, intent: str) -> bool:
        """Return True if this agent handles the given intent name."""
        return intent in self.intents

    def risk_level_for(self, _intent: str) -> RiskLevel:
        """Return risk level for an intent (defaults to the agent's baseline tier)."""
        return self.risk_level

    @abstractmethod
    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        """Execute the requested intent and return an AgentResult."""
