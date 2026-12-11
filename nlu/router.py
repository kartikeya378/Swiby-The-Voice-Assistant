"""3-tier NLU intent router: exact & regex rules -> RapidFuzz -> MiniLM similarity."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import threading
from typing import Any, Iterable

import numpy as np
from rapidfuzz import fuzz
import yaml

from kb.embeddings import (
    MiniLMSentenceEncoder as _MiniLMSentenceEncoder,
    SentenceEncoderBackend,
    find_local_hf_snapshot as _find_local_hf_snapshot,
    get_shared_minilm_encoder,
)
from nlu.corrector import DEFAULT_FILLER_WORDS, clean_command_fillers_and_duplicates

logger = logging.getLogger(__name__)

_DEFAULT_EXIT_PHRASES = ("bye", "bye bye", "bye-bye", "goodbye")
_DEFAULT_WAKE_SUFFIXES = (
    "swiby",
    "swee-bee",
    "sweeby",
    "swivy",
    "sweaty",
    "dooby",
    "doobie",
    "duby",
    "dubi",
)

_CORRECT_PREVIOUS_RE = re.compile(
    r"^\s*that was wrong[.,:\s]+i said\s+(.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
_LEARN_SPELLED_RE = re.compile(
    r"^\s*learn a new word[.,:\s]+spell it\s+(.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
_TELL_ME_ABOUT_RE = re.compile(
    r"^\s*tell me about\s+(?P<query>.+?)\s*[.!?]*\s*$",
    flags=re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(
    r"^\s*(?:why|how|when|where|did|do|does|was|were|would|could|should)\b",
    flags=re.IGNORECASE,
)
_NO_QUESTION_AUTO_INTENTS = frozenset({"security_lock", "knowledge_forget", "system_exit"})
_EXACT_ONLY_INTENTS = frozenset({"system_undo"})
_DRY_RUN_PIVOT_RE = re.compile(
    r"^(?P<prefix>.*?)\b(?P<cond>(?:if|f)\s+i)\s+(?P<verb>[a-z]+)\b[,:\s]+(?P<command>.+)$",
    flags=re.IGNORECASE,
)
_SHORT_DRY_RUN_PREFIXES = frozenset({"do", "would you do", "what do", "you do", "do you do"})
_DRY_RUN_VERBS = frozenset({"said", "say", "set"})


def _is_web_intent(intent: str) -> bool:
    """Return True for web_* intents that must always yield to system/local intents."""
    return intent.startswith("web_")

# Multi-word spoken letter phrases normalized before splitting single tokens.
_MULTIWORD_LETTERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdouble[\s-]+(?:u|you)\b", flags=re.IGNORECASE), "w"),
)

_SPOKEN_LETTER_MAP: dict[str, str] = {
    "a": "a",
    "ay": "a",
    "b": "b",
    "be": "b",
    "bee": "b",
    "c": "c",
    "see": "c",
    "sea": "c",
    "d": "d",
    "dee": "d",
    "e": "e",
    "ee": "e",
    "f": "f",
    "ef": "f",
    "eff": "f",
    "g": "g",
    "gee": "g",
    "h": "h",
    "aitch": "h",
    "i": "i",
    "eye": "i",
    "j": "j",
    "jay": "j",
    "k": "k",
    "kay": "k",
    "l": "l",
    "el": "l",
    "ell": "l",
    "m": "m",
    "em": "m",
    "n": "n",
    "en": "n",
    "o": "o",
    "oh": "o",
    "p": "p",
    "pee": "p",
    "q": "q",
    "cue": "q",
    "queue": "q",
    "r": "r",
    "are": "r",
    "s": "s",
    "es": "s",
    "ess": "s",
    "t": "t",
    "tea": "t",
    "tee": "t",
    "u": "u",
    "you": "u",
    "v": "v",
    "vee": "v",
    "w": "w",
    "x": "x",
    "ex": "x",
    "y": "y",
    "why": "y",
    "z": "z",
    "zee": "z",
    "zed": "z",
    "hyphen": "-",
    "dash": "-",
}


@dataclass(frozen=True)
class IntentMatch:
    """Matched NLU intent, parameters, confidence score, and clarification metadata."""

    intent: str
    params: dict[str, Any]
    confidence: float
    matched_by: str = "rule"
    needs_clarification: bool = False
    suggested_phrase: str | None = None


@dataclass(frozen=True)
class _ExampleEntry:
    """Flattened YAML example phrase linked to its parent intent."""

    intent: str
    phrase: str


@dataclass(frozen=True)
class _RegexRule:
    """Compiled regex pattern linked to its parent intent."""

    intent: str
    pattern: re.Pattern[str]


def _normalize_for_match(
    text: str,
    filler_words: Iterable[str] = DEFAULT_FILLER_WORDS,
) -> str:
    """Strip fillers, duplicate words, outer sentence punctuation, and collapse whitespace."""
    cleaned = re.sub(r"[!?.\"]+$", "", text.strip())
    cleaned = clean_command_fillers_and_duplicates(cleaned, filler_words)
    return re.sub(r"\s+", " ", cleaned).strip()


def _match_fuzzy_dry_run(norm: str) -> IntentMatch | None:
    """Match noisy dry-run queries only when 'if i said/say/set' (or close) is present."""
    hit = _DRY_RUN_PIVOT_RE.match(norm)
    if not hit:
        return None
    verb = hit.group("verb").strip().lower()
    if verb not in _DRY_RUN_VERBS and fuzz.ratio(verb, "said") < 70.0:
        return None
    cmd = hit.group("command").strip()
    if not cmd:
        return None
    prefix_norm = re.sub(r"[^a-z\s]", " ", hit.group("prefix").lower())
    prefix_norm = re.sub(r"\s+", " ", prefix_norm).strip()
    if prefix_norm in _SHORT_DRY_RUN_PREFIXES:
        return IntentMatch(
            intent="plan_dry_run",
            params={"command": cmd},
            confidence=0.90,
            matched_by="regex",
        )
    if fuzz.ratio(f"{prefix_norm} if i said".strip(), "what would you do if i said") >= 70.0:
        return IntentMatch(
            intent="plan_dry_run",
            params={"command": cmd},
            confidence=0.90,
            matched_by="regex",
        )
    return None


def parse_spelled_word(spoken_letters: str) -> str:
    """Build a canonical word from spoken letters (e.g., 's w i b y' -> 'swiby')."""
    text = spoken_letters.strip()
    if not text:
        raise ValueError("No letters provided to spell the word.")

    for pattern, letter in _MULTIWORD_LETTERS:
        text = pattern.sub(letter, text)

    tokens = [tok for tok in re.split(r"[\s,.\-]+", text) if tok]
    if not tokens:
        raise ValueError("No letters provided to spell the word.")

    if len(tokens) == 1 and tokens[0].lower() not in _SPOKEN_LETTER_MAP:
        cleaned = re.sub(r"[^A-Za-z0-9]", "", tokens[0]).lower()
        if not cleaned:
            raise ValueError("Could not parse any letters from spelled input.")
        return cleaned

    chars: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower in _SPOKEN_LETTER_MAP:
            chars.append(_SPOKEN_LETTER_MAP[lower])
        elif len(lower) == 1 and lower.isalnum():
            chars.append(lower)
        elif lower.isalpha():
            chars.append(lower)
        else:
            raise ValueError(f"Unrecognized spelled token: '{tok}'")

    word = "".join(chars).strip("-")
    if not word:
        raise ValueError("Could not build a valid word from spoken letters.")
    return word


class IntentRouter:
    """Routes transcripts through exact/regex rules -> RapidFuzz -> MiniLM similarity."""

    def __init__(
        self,
        intents_path: Path | None = None,
        rapidfuzz_threshold: float = 0.82,
        rapidfuzz_low_threshold: float = 0.65,
        semantic_threshold: float = 0.62,
        low_confidence_threshold: float = 0.40,
        exit_phrases: Iterable[str] = _DEFAULT_EXIT_PHRASES,
        wake_variants: Iterable[str] = _DEFAULT_WAKE_SUFFIXES,
        filler_words: Iterable[str] = DEFAULT_FILLER_WORDS,
        encoder: SentenceEncoderBackend | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Path | None = None,
        enable_semantic: bool = True,
        eager_semantic: bool | None = None,
    ) -> None:
        self._rapidfuzz_threshold = rapidfuzz_threshold
        self._rapidfuzz_low_threshold = rapidfuzz_low_threshold
        self._semantic_threshold = semantic_threshold
        self._low_confidence_threshold = low_confidence_threshold
        self._exit_phrases = {
            phrase.strip().lower() for phrase in exit_phrases if phrase.strip()
        }
        self._wake_suffixes = sorted(
            {variant.strip().lower() for variant in wake_variants if variant.strip()},
            key=len,
            reverse=True,
        )
        self._filler_words = tuple(
            str(w).strip().lower() for w in filler_words if str(w).strip()
        )
        self._encoder: SentenceEncoderBackend | None = encoder
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._enable_semantic = enable_semantic
        self._eager_semantic = (
            (encoder is not None) if eager_semantic is None else eager_semantic
        )
        self._semantic_lock = threading.Lock()

        self._exact_map: dict[str, str] = {}
        self._regex_rules: list[_RegexRule] = []
        self._examples: list[_ExampleEntry] = []
        self._example_embeddings: np.ndarray | None = None

        if intents_path is not None:
            self.load_intents(intents_path)

    def load_intents(self, intents_path: Path) -> None:
        """Load exact phrases, regex patterns, and example phrases from YAML."""
        resolved = intents_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Intents file not found: {resolved}")

        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        intents_raw = raw.get("intents")
        if not isinstance(intents_raw, dict):
            raise ValueError(f"Missing or invalid 'intents' mapping in {resolved}")

        self._exact_map = {}
        self._regex_rules = []
        self._examples = []
        self._example_embeddings = None

        for intent_name, spec in intents_raw.items():
            if not isinstance(spec, dict):
                continue
            name = str(intent_name).strip()
            for phrase in spec.get("exact") or []:
                norm = _normalize_for_match(str(phrase)).lower()
                if norm:
                    self._exact_map[norm] = name
                    self._examples.append(_ExampleEntry(intent=name, phrase=str(phrase).strip()))

            for pattern_str in spec.get("patterns") or []:
                compiled = re.compile(str(pattern_str), flags=re.IGNORECASE)
                self._regex_rules.append(_RegexRule(intent=name, pattern=compiled))

            for example in spec.get("examples") or []:
                clean_ex = str(example).strip()
                if clean_ex:
                    self._examples.append(_ExampleEntry(intent=name, phrase=clean_ex))

        if self._enable_semantic and self._examples and self._eager_semantic:
            self._build_example_embeddings()

    def warmup_semantic(self) -> None:
        """Lazily load MiniLM and precompute intent example embeddings."""
        if not self._enable_semantic or not self._examples:
            return
        if self._example_embeddings is not None:
            return
        self._build_example_embeddings()

    def _get_encoder(self) -> SentenceEncoderBackend | None:
        if not self._enable_semantic:
            return None
        if self._encoder is None:
            try:
                self._encoder = get_shared_minilm_encoder(
                    self._model_name, cache_dir=self._cache_dir
                )
            except Exception as exc:
                logger.warning("MiniLM encoder unavailable (%s); semantic routing disabled.", exc)
                self._enable_semantic = False
                return None
        return self._encoder

    def _build_example_embeddings(self) -> None:
        with self._semantic_lock:
            if self._example_embeddings is not None or not self._examples:
                return
            encoder = self._get_encoder()
            if encoder is None:
                return
            phrases = [entry.phrase for entry in self._examples]
            vecs = np.asarray(encoder.encode(phrases), dtype=np.float32)
            if vecs.ndim == 2 and vecs.shape[0] == len(phrases):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms > 0.0, norms, 1.0)
                self._example_embeddings = vecs / norms

    def _is_exit_phrase(self, text: str) -> bool:
        """Return True when the utterance is an exact exit command (with optional wake suffix)."""
        normalized = re.sub(r"[,!?.\"\']+", " ", text).strip().lower()
        normalized = re.sub(r"\s+", " ", normalized)
        if not normalized:
            return False
        if normalized in self._exit_phrases:
            return True
        for suffix in self._wake_suffixes:
            suffix_clean = re.sub(r"\s+", " ", suffix.replace("-", " ").strip())
            for candidate_suffix in (suffix, suffix_clean):
                if normalized.endswith(f" {candidate_suffix}"):
                    stem = normalized[: -len(candidate_suffix)].strip()
                    if stem in self._exit_phrases:
                        return True
        return False

    def _match_rules(self, cleaned: str, *, include_web: bool = True) -> IntentMatch | None:
        """Tier 1: built-in commands, YAML exact phrases, and YAML regex patterns.

        Non-web intents are checked before web intents so system commands take priority.
        """
        if self._is_exit_phrase(cleaned):
            return IntentMatch(
                intent="system_exit",
                params={},
                confidence=1.0,
                matched_by="exact",
            )

        correct_match = _CORRECT_PREVIOUS_RE.match(cleaned)
        if correct_match:
            canonical = correct_match.group(1).strip().strip(".,!?\"'")
            if canonical:
                return IntentMatch(
                    intent="vocab_correct_previous",
                    params={"canonical": canonical},
                    confidence=1.0,
                    matched_by="regex",
                )

        spell_match = _LEARN_SPELLED_RE.match(cleaned)
        if spell_match:
            return IntentMatch(
                intent="vocab_learn_spelled_word",
                params={"spoken_letters": spell_match.group(1).strip()},
                confidence=1.0,
                matched_by="regex",
            )

        norm = _normalize_for_match(cleaned, self._filler_words)
        norm_lower = norm.lower()
        if norm_lower in self._exact_map:
            intent_name = self._exact_map[norm_lower]
            if include_web or not _is_web_intent(intent_name):
                return IntentMatch(
                    intent=intent_name,
                    params={},
                    confidence=1.0,
                    matched_by="exact",
                    suggested_phrase=norm,
                )

        for web_pass in ((False, True) if include_web else (False,)):
            for rule in self._regex_rules:
                if _is_web_intent(rule.intent) is not web_pass:
                    continue
                regex_hit = rule.pattern.match(norm)
                if regex_hit:
                    params = {
                        k: v.strip() for k, v in regex_hit.groupdict().items() if v is not None
                    }
                    return IntentMatch(
                        intent=rule.intent,
                        params=params,
                        confidence=0.95,
                        matched_by="regex",
                    )

        dry_hit = _match_fuzzy_dry_run(norm)
        if dry_hit is not None:
            return dry_hit

        return None

    def _best_rapidfuzz(
        self, norm_lower: str, *, include_web: bool = True
    ) -> tuple[str, str, float] | None:
        """Tier 2: best RapidFuzz similarity across YAML exact and example phrases."""
        if not self._examples:
            return None
        best_intent = ""
        best_phrase = ""
        best_score = -1.0
        for entry in self._examples:
            if entry.intent in _EXACT_ONLY_INTENTS:
                continue
            if not include_web and _is_web_intent(entry.intent):
                continue
            score = fuzz.token_sort_ratio(norm_lower, entry.phrase.lower()) / 100.0
            if score > best_score:
                best_score = score
                best_intent = entry.intent
                best_phrase = entry.phrase
        return (best_intent, best_phrase, best_score) if best_score >= 0.0 else None

    def _best_semantic(
        self, norm: str, *, include_web: bool = True
    ) -> tuple[str, str, float] | None:
        """Tier 3: cosine similarity using MiniLM embeddings against YAML examples."""
        if not self._enable_semantic:
            return None
        if self._example_embeddings is None:
            self.warmup_semantic()
        if self._example_embeddings is None:
            return None
        encoder = self._get_encoder()
        if encoder is None:
            return None

        query_vec = np.asarray(encoder.encode([norm]), dtype=np.float32)
        if query_vec.ndim != 2 or query_vec.shape[0] == 0:
            return None
        q = query_vec[0]
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0.0:
            return None
        q = q / q_norm

        sims = self._example_embeddings @ q
        best_idx = -1
        best_sim = -1.0
        for idx, entry in enumerate(self._examples):
            if entry.intent in _EXACT_ONLY_INTENTS:
                continue
            if not include_web and _is_web_intent(entry.intent):
                continue
            val = float(sims[idx])
            if val > best_sim:
                best_sim = val
                best_idx = idx
        if best_idx < 0:
            return None
        score = float(max(0.0, min(1.0, best_sim)))
        entry = self._examples[best_idx]
        return entry.intent, entry.phrase, score

    def match(self, transcript: str) -> IntentMatch | None:
        """Match transcript via Rules -> RapidFuzz -> MiniLM, with Did-you-mean fallback."""
        cleaned = transcript.strip()
        if not cleaned:
            return None

        norm = _normalize_for_match(cleaned, self._filler_words)
        norm_lower = norm.lower()

        # Priority guard: "Tell me about X" always yields to any confident non-web intent.
        # Check Rules (norm, subject) -> RapidFuzz (subject, norm) -> MiniLM (subject, norm).
        tell_hit = _TELL_ME_ABOUT_RE.match(norm)
        if tell_hit:
            subject = tell_hit.group("query").strip()
            for candidate in (norm, subject):
                rule_sys = self._match_rules(candidate, include_web=False)
                if rule_sys is not None:
                    return rule_sys
            for candidate in (subject, norm):
                cand_norm = _normalize_for_match(candidate)
                rf_sys = self._best_rapidfuzz(cand_norm.lower(), include_web=False)
                if rf_sys is not None and rf_sys[2] >= self._rapidfuzz_threshold:
                    return IntentMatch(
                        intent=rf_sys[0],
                        params={},
                        confidence=rf_sys[2],
                        matched_by="rapidfuzz",
                        suggested_phrase=rf_sys[1],
                    )
            for candidate in (subject, norm):
                cand_norm = _normalize_for_match(candidate)
                sem_sys = self._best_semantic(cand_norm, include_web=False)
                if sem_sys is not None and sem_sys[2] >= self._semantic_threshold:
                    return IntentMatch(
                        intent=sem_sys[0],
                        params={},
                        confidence=sem_sys[2],
                        matched_by="minilm",
                        suggested_phrase=sem_sys[1],
                    )
            return IntentMatch(
                intent="web_search",
                params={"query": subject},
                confidence=0.80,
                matched_by="regex",
            )

        # Tier 1: Exact & regex rules (non-web checked before web)
        rule_hit = self._match_rules(cleaned, include_web=True)
        if rule_hit is not None:
            return rule_hit

        if not self._examples:
            return None

        # Tier 2: RapidFuzz (non-web priority over web)
        is_question = bool(_QUESTION_PREFIX_RE.match(norm))
        rf_sys = self._best_rapidfuzz(norm_lower, include_web=False)
        if (
            rf_sys is not None
            and rf_sys[2] >= self._rapidfuzz_threshold
            and not (is_question and rf_sys[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            return IntentMatch(
                intent=rf_sys[0],
                params={},
                confidence=rf_sys[2],
                matched_by="rapidfuzz",
                suggested_phrase=rf_sys[1],
            )
        rf_best = self._best_rapidfuzz(norm_lower, include_web=True)
        if (
            rf_best is not None
            and rf_best[2] >= self._rapidfuzz_threshold
            and not (is_question and rf_best[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            return IntentMatch(
                intent=rf_best[0],
                params={},
                confidence=rf_best[2],
                matched_by="rapidfuzz",
                suggested_phrase=rf_best[1],
            )

        # Tier 3: MiniLM embedding similarity (non-web priority over web)
        sem_sys = self._best_semantic(norm, include_web=False)
        if (
            sem_sys is not None
            and sem_sys[2] >= self._semantic_threshold
            and not (is_question and sem_sys[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            return IntentMatch(
                intent=sem_sys[0],
                params={},
                confidence=sem_sys[2],
                matched_by="minilm",
                suggested_phrase=sem_sys[1],
            )
        sem_best = self._best_semantic(norm, include_web=True)
        if (
            sem_best is not None
            and sem_best[2] >= self._semantic_threshold
            and not (is_question and sem_best[0] in _NO_QUESTION_AUTO_INTENTS)
        ):
            return IntentMatch(
                intent=sem_best[0],
                params={},
                confidence=sem_best[2],
                matched_by="minilm",
                suggested_phrase=sem_best[1],
            )

        # Low-confidence clarification ("Did you mean X?") preferring non-web intents.
        clarify_candidates: list[tuple[str, str, float, str]] = []
        for cand, method, thresh in (
            (sem_sys, "minilm", self._low_confidence_threshold),
            (rf_sys, "rapidfuzz", self._rapidfuzz_low_threshold),
            (sem_best, "minilm", self._low_confidence_threshold),
            (rf_best, "rapidfuzz", self._rapidfuzz_low_threshold),
        ):
            if (
                cand is not None
                and cand[2] >= thresh
                and not (is_question and cand[0] in _NO_QUESTION_AUTO_INTENTS)
            ):
                clarify_candidates.append((cand[0], cand[1], cand[2], method))

        if clarify_candidates:
            non_web = [c for c in clarify_candidates if not _is_web_intent(c[0])]
            pool = non_web if non_web else clarify_candidates
            best_intent, best_phrase, best_score, best_method = max(
                pool, key=lambda item: item[2]
            )
            return IntentMatch(
                intent=best_intent,
                params={},
                confidence=best_score,
                matched_by=best_method,
                needs_clarification=True,
                suggested_phrase=best_phrase,
            )

        return None
