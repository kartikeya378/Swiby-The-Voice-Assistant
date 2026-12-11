"""Vocabulary normalization, wake-word stripping, and RapidFuzz + Metaphone correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterable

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


DEFAULT_FILLER_WORDS: tuple[str, ...] = (
    "all set",
    "and then",
    "no, i mean",
    "no i mean",
    "can you",
    "could you",
    "would you",
    "actually",
    "i mean",
    "i said",
    "sorry",
    "wait",
    "then",
    "now",
    "okay",
    "ok",
    "no",
    "so",
    "hey",
    "hi",
    "hello",
    "please",
    "um",
    "uh",
    "kindly",
)
_FILLER_TRAILING_RE = re.compile(
    r"(?<=\S)[,\s]+please\s*[.!?]*$",
    flags=re.IGNORECASE,
)
_DUPLICATE_WORD_RE = re.compile(r"\b([a-z]{2,})\s+\1\b", flags=re.IGNORECASE)
_PRESERVED_DOUBLES = frozenset({"bye bye"})


def _build_leading_filler_re(filler_words: Iterable[str]) -> re.Pattern[str]:
    ordered = sorted(
        {re.escape(str(w).strip().lower()) for w in filler_words if str(w).strip()},
        key=len,
        reverse=True,
    )
    if not ordered:
        return re.compile(r"^(?!)$")
    alternation = "|".join(ordered)
    return re.compile(
        rf"^\s*(?:{alternation})(?:[,\s]+)(?=\S)",
        flags=re.IGNORECASE,
    )


def is_bare_filler(
    text: str,
    filler_words: Iterable[str] | None = None,
) -> bool:
    """Return True when text consists solely of a configured filler word or phrase."""
    words = filler_words if filler_words is not None else DEFAULT_FILLER_WORDS
    cleaned = re.sub(r"[!?.,\"']+", " ", text.strip()).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return True
    return cleaned in {str(w).strip().lower() for w in words if str(w).strip()}


def clean_command_fillers_and_duplicates(
    text: str,
    filler_words: Iterable[str] | None = None,
) -> str:
    """Strip configured leading filler phrases, trailing 'please', and consecutive duplicate words."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return ""
    if cleaned.lower().strip(".,!?") in _PRESERVED_DOUBLES:
        return cleaned

    words = tuple(filler_words) if filler_words is not None else DEFAULT_FILLER_WORDS
    leading_re = _build_leading_filler_re(words)
    for _ in range(6):
        updated = leading_re.sub("", cleaned).strip(" ,")
        if updated == cleaned:
            break
        cleaned = updated

    cleaned = _FILLER_TRAILING_RE.sub("", cleaned).strip()
    if cleaned.lower().strip(".,!?") in _PRESERVED_DOUBLES:
        return cleaned

    while True:
        collapsed = _DUPLICATE_WORD_RE.sub(r"\1", cleaned)
        if collapsed == cleaned:
            break
        cleaned = collapsed
    return cleaned


def _clean_phrase(text: str) -> str:
    """Trim whitespace and outer sentence punctuation."""
    return text.strip().strip(".,!?\"'").strip()


@dataclass(frozen=True)
class _ContextRuleSpec:
    """Loaded contextual connector/verb rule from vocabulary.yaml."""

    name: str
    canonical: str
    heard_as: tuple[str, ...]
    after_comma: bool
    after_phrases: tuple[str, ...]
    before_verbs: tuple[str, ...]
    after_tokens: tuple[str, ...]
    switch_non_query_followers: frozenset[str]
    blocked_comparatives: frozenset[str]
    command_clause_verbs: frozenset[str]


_QUERY_START_RE = re.compile(
    r"^\s*(?:play|search(?:\s+for)?|find)\b",
    flags=re.IGNORECASE,
)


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
        self._context_rules_raw: list[dict[str, Any]] = []
        self._context_rules: list[_ContextRuleSpec] = []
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

        rules_raw = raw.get("context_rules") or []
        if not isinstance(rules_raw, list):
            raise ValueError(f"'context_rules' in {path} must be a list.")
        self._context_rules_raw = [dict(item) for item in rules_raw if isinstance(item, dict)]
        self._context_rules = []
        for item in self._context_rules_raw:
            canonical = _clean_phrase(str(item.get("canonical", "")))
            heard_list = tuple(
                _clean_phrase(str(v)).lower()
                for v in (item.get("heard_as") or [])
                if _clean_phrase(str(v))
            )
            if not canonical or not heard_list:
                continue
            self._context_rules.append(
                _ContextRuleSpec(
                    name=str(item.get("name", canonical)),
                    canonical=canonical,
                    heard_as=heard_list,
                    after_comma=bool(item.get("after_comma", False)),
                    after_phrases=tuple(
                        sorted(
                            {
                                _clean_phrase(str(v)).lower()
                                for v in (item.get("after_phrases") or [])
                                if _clean_phrase(str(v))
                            },
                            key=len,
                            reverse=True,
                        )
                    ),
                    before_verbs=tuple(
                        _clean_phrase(str(v)).lower()
                        for v in (item.get("before_verbs") or [])
                        if _clean_phrase(str(v))
                    ),
                    after_tokens=tuple(
                        sorted(
                            {
                                _clean_phrase(str(v)).lower()
                                for v in (item.get("after_tokens") or [])
                                if _clean_phrase(str(v))
                            },
                            key=len,
                            reverse=True,
                        )
                    ),
                    switch_non_query_followers=frozenset(
                        _clean_phrase(str(v)).lower()
                        for v in (item.get("switch_non_query_followers") or [])
                        if _clean_phrase(str(v))
                    ),
                    blocked_comparatives=frozenset(
                        _clean_phrase(str(v)).lower()
                        for v in (item.get("blocked_comparatives") or [])
                        if _clean_phrase(str(v))
                    ),
                    command_clause_verbs=frozenset(
                        _clean_phrase(str(v)).lower()
                        for v in (item.get("command_clause_verbs") or [])
                        if _clean_phrase(str(v))
                    ),
                )
            )

    def _save(self) -> None:
        """Persist wake words and vocabulary entries back to vocabulary.yaml."""
        path: Path = self._config.vocabulary_path
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_wake = {
            "canonical": "swiby",
            "variants": [v for v, _ in self._wake_variants] or list(_DEFAULT_WAKE_WORDS),
        }
        existing_rules: list[dict[str, Any]] = list(self._context_rules_raw)
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                raw = yaml.safe_load(handle) or {}
            if isinstance(raw, dict):
                if isinstance(raw.get("wake_words"), dict):
                    existing_wake = raw["wake_words"]
                if not existing_rules and isinstance(raw.get("context_rules"), list):
                    existing_rules = raw["context_rules"]

        payload: dict[str, Any] = {
            "wake_words": existing_wake,
            "entries": self._entries,
        }
        if existing_rules:
            payload["context_rules"] = existing_rules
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

    @staticmethod
    def _last_clause(prefix: str) -> str:
        """Return text after the latest major clause delimiter (, or ;)."""
        idx = max(prefix.rfind(","), prefix.rfind(";"))
        return prefix[idx + 1 :] if idx >= 0 else prefix

    def _matches_connector_then(
        self,
        rule: _ContextRuleSpec,
        prefix: str,
        suffix: str,
        safe_next_search_aliases: set[str],
    ) -> bool:
        """Validate left comma/app/command context and right command-verb context."""
        m_next = re.match(r"^\s*([A-Za-z0-9']+)\b(?:\s+([A-Za-z0-9']+)\b)?", suffix)
        if not m_next:
            return False
        next_word = m_next.group(1).lower()
        next_second = (m_next.group(2) or "").lower()
        valid_right = (
            next_word in rule.before_verbs
            or next_word in safe_next_search_aliases
            or (next_word == "switch" and next_second == "for")
        )
        if not valid_right:
            return False

        stripped_prefix = prefix.rstrip()
        if not stripped_prefix:
            return False
        if rule.after_comma and stripped_prefix.endswith(","):
            return True

        clause = self._last_clause(stripped_prefix).strip()
        if not clause:
            return False
        if _QUERY_START_RE.match(clause):
            return False

        clause_lower = clause.lower()
        words = clause_lower.split()
        blocked = rule.blocked_comparatives or frozenset({"more", "less", "bigger", "smaller"})
        if words and words[-1] in blocked:
            return False

        for phrase in rule.after_phrases:
            if clause_lower == phrase or clause_lower.endswith(f" {phrase}"):
                # Guard against comparative prose such as "bigger notepad than ...".
                before_phrase = clause_lower[: len(clause_lower) - len(phrase)].strip().split()
                if before_phrase and before_phrase[-1] in blocked:
                    continue
                return True

        cmd_verbs = rule.command_clause_verbs or frozenset(rule.before_verbs)
        if words and words[0] in cmd_verbs and len(words) >= 2:
            return True
        return False

    def _matches_verb_search(
        self,
        rule: _ContextRuleSpec,
        heard_token: str,
        prefix: str,
        suffix: str,
    ) -> bool:
        """Validate left connector/app context and right 'for'/query context."""
        m_next = re.match(r"^\s*([A-Za-z0-9']+)\b", suffix)
        if not m_next:
            return False
        next_word = m_next.group(1).lower()
        if heard_token == "switch" and next_word in rule.switch_non_query_followers:
            return False

        stripped_prefix = prefix.rstrip()
        if not stripped_prefix:
            return False
        clause = self._last_clause(stripped_prefix).strip()
        clause_lower = re.sub(r"[,;]+$", "", clause.lower()).strip()
        if not clause_lower:
            return False

        matched_left: str | None = None
        for token in rule.after_tokens:
            if clause_lower == token or clause_lower.endswith(f" {token}"):
                matched_left = token
                break
        if matched_left is None:
            return False

        # Never rewrite inside a play/search title like "play Rock and Such a Song".
        if matched_left == "and":
            before_and = clause_lower[: len(clause_lower) - len("and")].strip()
            if _QUERY_START_RE.match(before_and) and not re.search(
                r"\bon\s+(?:youtube\s+music|youtube|spotify|wikipedia)\s*$",
                before_and,
            ):
                return False
        elif matched_left != "then" and _QUERY_START_RE.match(clause_lower):
            if not re.search(
                r"\bon\s+(?:youtube\s+music|youtube|spotify|wikipedia)\s*$",
                clause_lower,
            ):
                return False
        return True

    def _apply_context_rules(self, text: str) -> str:
        """Apply YAML-driven contextual connector/verb rules without touching titles."""
        if not self._context_rules:
            return text

        safe_search_aliases: set[str] = set()
        for rule in self._context_rules:
            if rule.name == "verb_search" or rule.canonical == "search":
                safe_search_aliases.update(
                    tok for tok in rule.heard_as if tok not in {"switch", "such"}
                )

        current = text
        # Apply connector_then first (e.g. dan -> then), then verb_search (serch -> search).
        ordered_rules = sorted(
            self._context_rules,
            key=lambda r: 0 if (r.name == "connector_then" or r.canonical == "then") else 1,
        )
        for rule in ordered_rules:
            pattern = re.compile(
                r"\b(" + "|".join(re.escape(w) for w in rule.heard_as) + r")\b",
                flags=re.IGNORECASE,
            )

            def _replace(match: re.Match[str], active_rule: _ContextRuleSpec = rule) -> str:
                prefix = current[: match.start()]
                suffix = current[match.end() :]
                token_lower = match.group(1).lower()
                if active_rule.name == "connector_then" or active_rule.canonical == "then":
                    ok = self._matches_connector_then(
                        active_rule, prefix, suffix, safe_search_aliases
                    )
                else:
                    ok = self._matches_verb_search(
                        active_rule, token_lower, prefix, suffix
                    )
                if not ok:
                    return match.group(0)
                return active_rule.canonical

            current = pattern.sub(_replace, current)
        return current

    def correct(self, transcript: str) -> str:
        """Apply aliases, fuzzy token matching, and contextual connector rules."""
        text = transcript.strip()
        if not text:
            return ""

        # First apply exact multi-word and single-word heard_as replacements.
        for pattern, canonical in self._alias_patterns:
            text = pattern.sub(canonical, text)

        # Then apply token-level RapidFuzz + Metaphone matching.
        text = _TOKEN_RE.sub(lambda m: self._fuzzy_match_token(m.group(0)), text)

        # Finally apply contextual connector/verb disambiguation from vocabulary.yaml.
        return self._apply_context_rules(text)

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
