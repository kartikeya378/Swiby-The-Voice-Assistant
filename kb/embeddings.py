"""Shared offline all-MiniLM-L6-v2 sentence embedding backend (cached locally)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Protocol, Sequence

import numpy as np


class SentenceEncoderBackend(Protocol):
    """Protocol for MiniLM or test-double sentence embedding encoders."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (len(texts), dim)."""


def find_local_hf_snapshot(model_name: str, cache_dir: Path | None) -> Path | None:
    """Return local HuggingFace snapshot directory if model files are already cached."""
    if cache_dir is None:
        return None
    repo_dir = cache_dir / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        candidate = snapshots_dir / rev
        if (candidate / "config.json").is_file():
            return candidate
    for child in sorted(snapshots_dir.iterdir()):
        if child.is_dir() and (child / "config.json").is_file():
            return child
    return None


class MiniLMSentenceEncoder:
    """Lazy wrapper around sentence-transformers MiniLM (CPU, offline after fetch)."""

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        local_snapshot = find_local_hf_snapshot(model_name, cache_dir)
        if local_snapshot is not None:
            self._model = SentenceTransformer(
                str(local_snapshot),
                device="cpu",
                local_files_only=True,
            )
            return

        kwargs: dict[str, Any] = {"device": "cpu"}
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs["cache_folder"] = str(cache_dir)
        try:
            self._model = SentenceTransformer(
                model_name, local_files_only=True, **kwargs
            )
        except Exception:
            self._model = SentenceTransformer(model_name, **kwargs)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


_SHARED_LOCK = threading.Lock()
_SHARED_ENCODERS: dict[tuple[str, str], MiniLMSentenceEncoder] = {}


def get_shared_minilm_encoder(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir: Path | None = Path("models/minilm"),
) -> MiniLMSentenceEncoder:
    """Return a cached MiniLM encoder shared across IntentRouter and KnowledgeBase."""
    cache_key = (model_name, str(cache_dir.resolve()) if cache_dir is not None else "")
    with _SHARED_LOCK:
        cached = _SHARED_ENCODERS.get(cache_key)
        if cached is None:
            cached = MiniLMSentenceEncoder(model_name=model_name, cache_dir=cache_dir)
            _SHARED_ENCODERS[cache_key] = cached
        return cached
