"""Allowlisted local document reader, chunker, and KB indexer (untrusted content)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Sequence

from agents.system_agent import load_allowlist
from agents.web_client import sanitize_untrusted_text
from core.config import KnowledgeConfig
from kb.store import KnowledgeBase

_LINE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]+")


@dataclass(frozen=True)
class IndexingSummary:
    """Summary returned after indexing files from allowlisted folders."""

    files_indexed: int
    chunks_indexed: int
    skipped_files: int
    file_names: tuple[str, ...]


def sanitize_document_text(raw: str) -> str:
    """Remove control/ANSI characters from extracted document text."""
    lines = [
        sanitize_untrusted_text(_LINE_CTRL_RE.sub(" ", line), max_len=2000)
        for line in str(raw or "").splitlines()
    ]
    return "\n".join(line for line in lines if line)


def chunk_text(
    text: str,
    *,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[str]:
    """Split text cleanly into overlapping character-bounded chunks on word boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    size = max(100, int(chunk_size))
    step_overlap = max(0, min(int(overlap), size // 2))
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(total, start + size)
        if end < total:
            split_at = cleaned.rfind(" ", start + size // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        next_start = max(start + 1, end - step_overlap)
        start = next_start
    return chunks


def extract_document_text(
    path: Path,
    *,
    pdf_reader: Callable[[Path], str] | None = None,
    docx_reader: Callable[[Path], str] | None = None,
) -> str:
    """Extract sanitized text from .txt, .md, .pdf, or .docx files."""
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return sanitize_document_text(path.read_text(encoding="utf-8", errors="replace"))

    if ext == ".pdf":
        if pdf_reader is not None:
            return sanitize_document_text(pdf_reader(path))
        import logging
        from pypdf import PdfReader

        logging.getLogger("pypdf").setLevel(logging.ERROR)
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return sanitize_document_text("\n".join(pages))

    if ext == ".docx":
        if docx_reader is not None:
            return sanitize_document_text(docx_reader(path))
        import docx

        doc = docx.Document(str(path))
        parts: list[str] = [p.text for p in doc.paragraphs if p.text]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return sanitize_document_text("\n".join(parts))

    raise ValueError(f"Unsupported document extension: {ext}")


def _is_within_allowed(path: Path, allowed_dirs: Sequence[Path]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return any(resolved.is_relative_to(base.resolve()) for base in allowed_dirs)


class DocumentIndexer:
    """Walks allowlisted folders and indexes PDF, DOCX, TXT, and MD chunks into KB."""

    def __init__(
        self,
        kb: KnowledgeBase,
        config: KnowledgeConfig,
        *,
        allowed_dirs: Sequence[Path] | None = None,
        pdf_reader: Callable[[Path], str] | None = None,
        docx_reader: Callable[[Path], str] | None = None,
    ) -> None:
        self._kb = kb
        self._config = config
        self._allowed_dirs: tuple[Path, ...] = (
            tuple(Path(p).expanduser().resolve() for p in allowed_dirs)
            if allowed_dirs is not None
            else load_allowlist(config.allowlist_path).file_search.directories
        )
        self._pdf_reader = pdf_reader
        self._docx_reader = docx_reader

    def _select_target_dirs(self, folder_hint: str | None) -> tuple[Path, ...]:
        if not folder_hint or not folder_hint.strip():
            return self._allowed_dirs
        hint = folder_hint.strip().lower()
        matched = tuple(
            d for d in self._allowed_dirs if hint in d.name.lower() or hint in str(d).lower()
        )
        return matched if matched else self._allowed_dirs

    def index_folders(self, folder_hint: str | None = None) -> IndexingSummary:
        """Index supported documents within allowlisted folders into document_chunks."""
        exts = {ext.lower() for ext in self._config.allowed_extensions}
        max_bytes = int(self._config.max_file_size_mb * 1024 * 1024)
        targets = self._select_target_dirs(folder_hint)

        files_indexed = 0
        chunks_indexed = 0
        skipped = 0
        file_names: list[str] = []

        for base_dir in targets:
            if not base_dir.is_dir():
                continue
            for item in sorted(base_dir.rglob("*")):
                if not item.is_file():
                    continue
                if item.suffix.lower() not in exts:
                    continue
                if not _is_within_allowed(item, self._allowed_dirs):
                    skipped += 1
                    continue
                try:
                    stat = item.stat()
                    if stat.st_size > max_bytes or stat.st_size == 0:
                        skipped += 1
                        continue
                    text = extract_document_text(
                        item,
                        pdf_reader=self._pdf_reader,
                        docx_reader=self._docx_reader,
                    )
                except Exception:
                    skipped += 1
                    continue

                chunks = chunk_text(
                    text,
                    chunk_size=self._config.chunk_size_chars,
                    overlap=self._config.chunk_overlap_chars,
                )
                if not chunks:
                    skipped += 1
                    continue
                ids = self._kb.replace_document_chunks(
                    file_path=item.resolve(),
                    file_name=item.name,
                    chunks=chunks,
                    file_mtime=stat.st_mtime,
                )
                if ids:
                    files_indexed += 1
                    chunks_indexed += len(ids)
                    file_names.append(item.name)

        return IndexingSummary(
            files_indexed=files_indexed,
            chunks_indexed=chunks_indexed,
            skipped_files=skipped,
            file_names=tuple(file_names),
        )
