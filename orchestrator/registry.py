"""Agent registry mapping intents to registered Swiby agents."""

from __future__ import annotations

from typing import Iterable

from orchestrator.base import Agent


class AgentRegistry:
    """Thread-safe-friendly registry of Swiby agents by name and intent."""

    def __init__(self, agents: Iterable[Agent] = ()) -> None:
        self._agents: dict[str, Agent] = {}
        for agent in agents:
            self.register(agent)

    def register(self, agent: Agent) -> None:
        """Register an Agent instance; rejects duplicate agent names."""
        if not agent.name:
            raise ValueError("Agent name must be non-empty.")
        if agent.name in self._agents:
            raise ValueError(f"Agent '{agent.name}' is already registered.")
        self._agents[agent.name] = agent

    def unregister(self, name: str) -> None:
        """Remove a registered agent by name if present."""
        self._agents.pop(name, None)

    def get(self, name: str) -> Agent | None:
        """Return a registered agent by name, or None."""
        return self._agents.get(name)

    def find_for_intent(self, intent: str) -> Agent | None:
        """Return the first registered agent whose can_handle(intent) is True."""
        for agent in self._agents.values():
            if agent.can_handle(intent):
                return agent
        return None

    def all_agents(self) -> tuple[Agent, ...]:
        """Return all registered agents in registration order."""
        return tuple(self._agents.values())

    def supported_intents(self) -> tuple[str, ...]:
        """Return all unique intents declared across registered agents."""
        seen: list[str] = []
        for agent in self._agents.values():
            for intent in agent.intents:
                if intent not in seen:
                    seen.append(intent)
        return tuple(seen)
