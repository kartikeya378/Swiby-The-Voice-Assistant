"""Named automation routines loaded from config/routines.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rapidfuzz import fuzz
import yaml


@dataclass(frozen=True)
class RoutineDefinition:
    """Named sequence of voice commands executed via Planner & PermissionGate."""

    name: str
    description: str
    steps: tuple[str, ...]


class RoutineManager:
    """Loads and resolves named routines defined in config/routines.yaml."""

    def __init__(self, routines_path: Path | None = None) -> None:
        self._routines: dict[str, RoutineDefinition] = {}
        if routines_path is not None and routines_path.is_file():
            self.load(routines_path)

    def load(self, routines_path: Path) -> None:
        """Parse routines YAML mapping into RoutineDefinition entries."""
        resolved = routines_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Routines file not found: {resolved}")

        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError("Root of routines.yaml must be a mapping.")

        routines_raw = raw.get("routines") or {}
        if not isinstance(routines_raw, dict):
            raise ValueError("'routines' in routines.yaml must be a mapping.")

        loaded: dict[str, RoutineDefinition] = {}
        for name, spec in routines_raw.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid routine definition for '{name}'.")
            clean_name = str(name).strip().lower()
            desc = str(spec.get("description", "")).strip()
            raw_steps: Iterable[object] = spec.get("steps") or ()
            steps = tuple(str(s).strip() for s in raw_steps if str(s).strip())
            if clean_name and steps:
                loaded[clean_name] = RoutineDefinition(
                    name=clean_name,
                    description=desc,
                    steps=steps,
                )
        self._routines = loaded

    def list_routines(self) -> tuple[RoutineDefinition, ...]:
        """Return all configured routines in definition order."""
        return tuple(self._routines.values())

    def get_routine(self, name: str) -> RoutineDefinition | None:
        """Resolve a routine name by exact match or RapidFuzz similarity."""
        cleaned = name.strip().lower()
        if not cleaned:
            return None
        if cleaned in self._routines:
            return self._routines[cleaned]

        best_score = 0.0
        best_routine: RoutineDefinition | None = None
        for rname, definition in self._routines.items():
            score = float(fuzz.token_sort_ratio(cleaned, rname))
            if score > best_score:
                best_score = score
                best_routine = definition
        if best_score >= 80.0:
            return best_routine
        return None
