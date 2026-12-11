"""Vocabulary normalization, wake-word stripping, and RapidFuzz + Metaphone correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import jellyfish
from rapidfuzz import fuzz
import yaml

from core.config import NluConfig

_DEFAULT_WAKE_WORDS = (
    "swiby",
    "swee-bee",
    "sweeby",
    "sweebee",
    "swibi",
    "swivy",
    "sweaty",
    "dooby",
    "doobie",
    "duby",
    "dubi",
)
_GREETING_PREFIX_RE = re.compile(
    r"^\s*(?:hey|hi|hello|ok|okay)[,.:!\s]+(.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)
_TOKEN_RE = re.compile(r"\b[A-Za-z0-9']+\b")
_LEADING_WORD_RE = re.compile(
    r"^\s*[^\w\s]*([A-Za-z0-9']+)[^\w\s]*(.*)$",
    flags=re.DOTALL,
)
_LEADING_TWO_WORDS_RE = re.compile(
    r"^\s*[^\w\s]*([A-Za-z0-9']+)[\s\-]+([A-Za-z0-9']+)[^\w\s]*(.*)$",
    flags=re.DOTALL,
)


_EXCLUDED_WAKE_WORDS = frozenset({"sweetie", "sweet", "sweetpea", "sweetb"})


@dataclass(frozen=True)
class _TargetVariant:
    """Internal index entry mapping a canonical word or alias to its canonical form."""

    variant_lower: str
    metaphone: str
    canonical: str


def _clean_phrase(text: str) -> str:
    """Trim whitespace and outer sentence punctuation."""
    return text.strip().strip(".,!?\"'").strip()


class VocabularyCorrector:
    """Loads config/vocabulary.yaml, strips wake words, and corrects transcripts."""

    def __init__(self, config: NluConfig) -> None:
        self._config = config
        self._wake_variants: list[tuple[str, str]] = []
        self._wake_compact_variants: list[tuple[str, str]] = []
        self._entries: list[dict[str, Any]] = []
        self._canonical_map: dict[str, str] = {}
        self._alias_patterns: list[tuple[re.Pattern[str], str]] = []
        self._targets: list[_TargetVariant] = []
        self.reload()

    @property
    def wake_variants(self) -> tuple[str, ...]:
        """Configured wake-word variants from vocabulary.yaml."""
        return tuple(variant for variant, _meta in self._wake_variants)

    def reload(self) -> None:
        """Load vocabulary.yaml and rebuild exact + fuzzy lookup tables."""
        path = self._config.vocabulary_path
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                raw = yaml.safe_load(handle) or {}
        else:
            raw = {}

        if not isinstance(raw, dict):
            raise ValueError(f"Root of {path} must be a YAML mapping.")

        wake_raw = raw.get("wake_words") or {}
        variants_raw = (
            wake_raw.get("variants")
            if isinstance(wake_raw, dict) and isinstance(wake_raw.get("variants"), list)
            else list(_DEFAULT_WAKE_WORDS)
        )
        self._wake_variants = [
            (str(v).strip().lower(), jellyfish.metaphone(str(v).strip().lower()))
            for v in variants_raw
            if str(v).strip()
        ]
        self._wake_compact_variants = []
        for variant, _meta in self._wake_variants:
            compact = re.sub(r"[\s\-]+", "", variant)
            self._wake_compact_variants.append((compact, jellyfish.metaphone(compact)))

        entries_raw = raw.get("entries") or []
        if not isinstance(entries_raw, list):
            raise ValueError(f"'entries' in {path} must be a list.")

        self._entries = []
        self._canonical_map = {}
        alias_pairs: list[tuple[str, str]] = []
        self._targets = []

        for item in entries_raw:
            if not isinstance(item, dict):
                continue
            word = _clean_phrase(str(item.get("word", "")))
            if not word:
                continue
            heard_raw = item.get("heard_as") or []
            heard_list: list[str] = []
            seen_aliases: set[str] = set()
            for alias_obj in heard_raw:
                alias = _clean_phrase(str(alias_obj))
                if alias and alias.lower() not in seen_aliases:
                    seen_aliases.add(alias.lower())
                    heard_list.append(alias)

            self._entries.append({"word": word, "heard_as": heard_list})
            self._canonical_map[word.lower()] = word
            self._targets.append(
                _TargetVariant(
                    variant_lower=word.lower(),
                    metaphone=jellyfish.metaphone(word.lower()),
                    canonical=word,
                )
            )
            for alias in heard_list:
                alias_lower = alias.lower()
                alias_pairs.append((alias_lower, word))
                self._targets.append(
                    _TargetVariant(
                        variant_lower=alias_lower,
                        metaphone=jellyfish.metaphone(alias_lower),
                        canonical=word,
                    )
                )

        # Match longest multi-word aliases first so phrases override sub-tokens.
        alias_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
        self._alias_patterns = [
            (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", flags=re.IGNORECASE), canonical)
            for alias, canonical in alias_pairs
        ]

    def _save(self) -> None:
        """Persist wake words and vocabulary entries back to vocabulary.yaml."""
        path: Path = self._config.vocabulary_path
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_wake = {
            "canonical": "swiby",
            "variants": [v for v, _ in self._wake_variants] or list(_DEFAULT_WAKE_WORDS),
        }
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                raw = yaml.safe_load(handle) or {}
            if isinstance(raw, dict) and isinstance(raw.get("wake_words"), dict):
                existing_wake = raw["wake_words"]

        payload = {
            "wake_words": existing_wake,
            "entries": self._entries,
        }
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)

    def _matches_wake_candidate(self, candidate: str, variants: list[tuple[str, str]]) -> bool:
        """Check whether a normalized candidate matches a wake-word variant."""
        cand_lower = candidate.lower()
        if cand_lower in _EXCLUDED_WAKE_WORDS:
            return False
        cand_meta = jellyfish.metaphone(cand_lower)
        for variant, variant_meta in variants:
            if cand_lower == variant:
                return True
            score = fuzz.ratio(cand_lower, variant)
            if score >= self._config.wake_word_threshold:
                return True
            if (
                cand_meta
                and cand_meta == variant_meta
                and score >= self._config.metaphone_min_score
            ):
                return True
        return False

    def extract_wake_word(self, transcript: str) -> tuple[bool, str]:
        """Detect and strip a leading wake-word variant, returning (matched, remainder)."""
        cleaned = transcript.strip()
        if not cleaned:
            return False, ""

        # Allow an optional greeting before the wake word (e.g., "Hey, swiby, ...").
        candidates = [cleaned]
        greeting_match = _GREETING_PREFIX_RE.match(cleaned)
        if greeting_match and greeting_match.group(1).strip():
            candidates.append(greeting_match.group(1).strip())

        for candidate in candidates:
            # Check hyphenated or two-word forms like "Swee-bee, ..." first.
            two_match = _LEADING_TWO_WORDS_RE.match(candidate)
            if two_match:
                compact = f"{two_match.group(1)}{two_match.group(2)}"
                if self._matches_wake_candidate(compact, self._wake_compact_variants):
                    return True, two_match.group(3).strip()

            match = _LEADING_WORD_RE.match(candidate)
            if match:
                first_word = match.group(1)
                remainder = match.group(2).strip()
                if self._matches_wake_candidate(first_word, self._wake_variants):
                    return True, remainder

        return False, cleaned

    def strip_wake_word(self, transcript: str) -> str:
        """Strip one or more leading wake-word variants from a transcript via fuzzy matching."""
        current = transcript.strip()
        while current:
            matched, remainder = self.extract_wake_word(current)
            if not matched or remainder == current:
                break
            current = remainder.strip()
        return current

    def _fuzzy_match_token(self, token: str) -> str:
        """Replace a single token using RapidFuzz and Metaphone against vocabulary."""
        token_lower = token.lower()
        if token_lower in self._canonical_map:
            return self._canonical_map[token_lower]
        if len(token_lower) < self._config.min_token_length or not self._targets:
            return token

        token_meta = jellyfish.metaphone(token_lower)
        best_canonical = token
        best_rank = -1.0

        for target in self._targets:
            rf_score = fuzz.ratio(token_lower, target.variant_lower)
            phonetic_match = bool(token_meta and token_meta == target.metaphone)
            qualifies = rf_score >= self._config.fuzzy_threshold or (
                phonetic_match and rf_score >= self._config.metaphone_min_score
            )
            if not qualifies:
                continue

            rank = rf_score + (self._config.metaphone_bonus if phonetic_match else 0.0)
            if rank > best_rank:
                best_rank = rank
                best_canonical = target.canonical

        return best_canonical

    def correct(self, transcript: str) -> str:
        """Apply exact heard_as aliases, then RapidFuzz + Metaphone fuzzy correction."""
        text = transcript.strip()
        if not text:
            return ""

        # First apply exact multi-word and single-word heard_as replacements.
        for pattern, canonical in self._alias_patterns:
            text = pattern.sub(canonical, text)

        # Then apply token-level RapidFuzz + Metaphone matching.
        return _TOKEN_RE.sub(lambda m: self._fuzzy_match_token(m.group(0)), text)

    def add_word(self, canonical_word: str) -> str:
        """Add a canonical word to vocabulary.yaml if not already present."""
        word = _clean_phrase(canonical_word)
        if not word:
            raise ValueError("Cannot learn an empty word.")

        for entry in self._entries:
            if str(entry["word"]).lower() == word.lower():
                return str(entry["word"])

        self._entries.append({"word": word, "heard_as": []})
        self._save()
        self.reload()
        return word

    def add_alias(self, canonical_word: str, heard_as: str) -> tuple[str, str]:
        """Save a misheard phrase as a heard_as alias for canonical_word."""
        word = _clean_phrase(canonical_word)
        alias = _clean_phrase(heard_as)
        if not word or not alias:
            raise ValueError("Both canonical word and heard_as alias must be non-empty.")

        target_entry: dict[str, Any] | None = None
        for entry in self._entries:
            if str(entry["word"]).lower() == word.lower():
                target_entry = entry
                break

        if target_entry is None:
            target_entry = {"word": word, "heard_as": []}
            self._entries.append(target_entry)

        existing = [str(a).lower() for a in target_entry["heard_as"]]
        if alias.lower() != str(target_entry["word"]).lower() and alias.lower() not in existing:
            target_entry["heard_as"].append(alias)

        self._save()
        self.reload()
        return str(target_entry["word"]), alias
