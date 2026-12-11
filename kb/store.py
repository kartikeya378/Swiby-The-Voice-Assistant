"""SQLite/SQLCipher knowledge base with FTS5, sqlite-vec hybrid search, and hash-chained logs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import secrets
import sqlite3
import threading
from typing import Any

import numpy as np
import sqlite_vec

from core.config import KbConfig
from kb.embeddings import SentenceEncoderBackend, get_shared_minilm_encoder
from security.speaker_id import KeyringBackend, _KeyringAdapter

GENESIS_UNMATCHED_HASH = "0" * 64


@dataclass(frozen=True)
class UnmatchedRecord:
    """A transcript logged when no intent matched, chained with SHA-256."""

    id: int
    timestamp: str
    raw_transcript: str
    normalized_transcript: str
    prev_hash: str = ""
    record_hash: str = ""


@dataclass(frozen=True)
class UnmatchedChainResult:
    """Verification outcome of the unmatched-command SHA-256 chain."""

    valid: bool
    entries_checked: int
    error: str | None = None
    failed_id: int | None = None


@dataclass(frozen=True)
class NoteRecord:
    """A saved user note."""

    id: int
    created_at: str
    content: str


@dataclass(frozen=True)
class FactRecord:
    """A personal fact remembered from 'remember that ...'."""

    id: int
    created_at: str
    content: str


@dataclass(frozen=True)
class TodoRecord:
    """A task item on the local to-do list."""

    id: int
    created_at: str
    task: str
    done: bool
    completed_at: str | None


@dataclass(frozen=True)
class ReminderRecord:
    """A scheduled reminder stored in the local KB."""

    id: int
    created_at: str
    due_at: str
    text: str
    fired: bool


@dataclass(frozen=True)
class DocumentChunkRecord:
    """An indexed chunk extracted from an allowlisted local document."""

    id: int
    file_path: str
    file_name: str
    chunk_index: int
    content: str
    file_mtime: float
    indexed_at: str
    untrusted: bool = True


@dataclass(frozen=True)
class WebCacheEntry:
    """Cached web API/RSS response stored with source URL, fetch time, TTL, and expiry."""

    cache_key: str
    source_url: str
    fetched_at: str
    ttl_seconds: int
    expires_at: str
    payload: dict[str, Any]

    def _parse_utc(self, iso_value: str) -> datetime:
        parsed = datetime.fromisoformat(iso_value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

    def expiry_datetime(self) -> datetime:
        """Return UTC expiry datetime derived from expires_at or fetched_at + ttl_seconds."""
        if self.expires_at.strip():
            return self._parse_utc(self.expires_at)
        return self._parse_utc(self.fetched_at) + timedelta(seconds=int(self.ttl_seconds))

    def age_seconds(self, now: datetime | None = None) -> float:
        """Return elapsed seconds since fetched_at."""
        ref = now if now is not None else datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        fetched_dt = self._parse_utc(self.fetched_at)
        return max(0.0, (ref - fetched_dt).total_seconds())

    def is_expired(self, now: datetime | None = None) -> bool:
        """Return True when now is at or past expiry_datetime."""
        ref = now if now is not None else datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        return ref >= self.expiry_datetime()

    def is_fresh(self, now: datetime | None = None) -> bool:
        """Return True while cached entry has not expired."""
        return not self.is_expired(now=now)


@dataclass(frozen=True)
class KnowledgeHit:
    """Merged FTS5 + vector search result with source citation."""

    source_type: str
    source_key: str
    citation: str
    content: str
    score: float
    untrusted: bool = False


_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _compute_unmatched_hash(
    *,
    timestamp: str,
    raw_transcript: str,
    normalized_transcript: str,
    prev_hash: str,
) -> str:
    payload = {
        "timestamp": timestamp,
        "raw_transcript": raw_transcript,
        "normalized_transcript": normalized_transcript,
        "prev_hash": prev_hash,
    }
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _summarize_web_payload(
    cache_key: str,
    source_url: str,
    payload: dict[str, Any],
) -> str:
    """Build compact searchable summary text from a cached web payload."""
    parts: list[str] = []
    if payload.get("title"):
        parts.append(str(payload["title"]))
    if payload.get("extract"):
        parts.append(str(payload["extract"])[:450])
    if payload.get("location") and payload.get("description"):
        parts.append(
            f"Weather in {payload['location']} ({payload.get('day', 'today')}): {payload['description']}"
        )
    if payload.get("query") and isinstance(payload.get("results"), list):
        titles = [str(r.get("title", "")) for r in payload["results"][:3] if isinstance(r, dict)]
        snippets = [str(r.get("body", ""))[:140] for r in payload["results"][:2] if isinstance(r, dict)]
        parts.append(f"Search {payload['query']}: " + "; ".join(t for t in titles if t))
        parts.extend(s for s in snippets if s)
    if isinstance(payload.get("headlines"), list):
        parts.extend(
            str(h.get("title", ""))
            for h in payload["headlines"][:4]
            if isinstance(h, dict) and h.get("title")
        )
    if payload.get("from") and payload.get("to") and payload.get("converted") is not None:
        parts.append(
            f"{payload.get('amount', 1)} {payload['from']} = {payload['converted']} {payload['to']}"
        )
    summary = " | ".join(p.strip() for p in parts if p and p.strip())
    return summary or f"{cache_key} ({source_url})"


def get_or_create_kb_key(
    *,
    service_name: str = "swiby.kb",
    username: str = "kb_sqlcipher_key",
    keyring_backend: KeyringBackend | None = None,
) -> str:
    """Fetch existing 256-bit SQLCipher key from OS keyring or generate and store one."""
    backend = keyring_backend if keyring_backend is not None else _KeyringAdapter()
    existing = backend.get_password(service_name, username)
    if existing and existing.strip():
        return existing.strip()
    generated = secrets.token_hex(32)
    backend.set_password(service_name, username, generated)
    return generated


def open_kb_connection(
    db_path: Path,
    *,
    encrypted: bool = False,
    encryption_key: str | None = None,
    keyring_service: str = "swiby.kb",
    keyring_username: str = "kb_sqlcipher_key",
    keyring_backend: KeyringBackend | None = None,
    load_vec: bool = True,
) -> Any:
    """Open sqlite3 or SQLCipher connection, applying keyring key and sqlite-vec extension."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if encrypted:
        import sqlcipher3

        key = encryption_key or get_or_create_kb_key(
            service_name=keyring_service,
            username=keyring_username,
            keyring_backend=keyring_backend,
        )
        conn: Any = sqlcipher3.connect(str(db_path), check_same_thread=False)
        escaped = key.replace("'", "''")
        conn.execute(f"PRAGMA key = '{escaped}'")
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    else:
        conn = sqlite3.connect(str(db_path), check_same_thread=False)

    if load_vec:
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
    return conn


class KnowledgeBase:
    """SQLite/SQLCipher + FTS5 + sqlite-vec store for notes, facts, todos, reminders, docs, and logs."""

    def __init__(
        self,
        db_path: Path,
        *,
        encrypted: bool = False,
        encryption_key: str | None = None,
        keyring_service: str = "swiby.kb",
        keyring_key_username: str = "kb_sqlcipher_key",
        keyring_backend: KeyringBackend | None = None,
        encoder: SentenceEncoderBackend | None = None,
        embedding_dim: int = 384,
        minilm_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        minilm_cache_dir: Path | None = Path("models/minilm"),
        fts_weight: float = 0.45,
        vector_weight: float = 0.55,
        enable_vectors: bool = True,
    ) -> None:
        self._db_path = db_path
        self._encrypted = encrypted
        self._embedding_dim = max(1, int(embedding_dim))
        self._minilm_model_name = minilm_model_name
        self._minilm_cache_dir = minilm_cache_dir
        self._fts_weight = float(fts_weight)
        self._vector_weight = float(vector_weight)
        self._enable_vectors = enable_vectors
        self._encoder: SentenceEncoderBackend | None = encoder
        self._lock = threading.RLock()
        self._conn = open_kb_connection(
            db_path,
            encrypted=encrypted,
            encryption_key=encryption_key,
            keyring_service=keyring_service,
            keyring_username=keyring_key_username,
            keyring_backend=keyring_backend,
            load_vec=enable_vectors,
        )
        self._init_schema()

    @classmethod
    def from_config(
        cls,
        config: KbConfig,
        *,
        encoder: SentenceEncoderBackend | None = None,
        keyring_backend: KeyringBackend | None = None,
        encryption_key: str | None = None,
    ) -> KnowledgeBase:
        """Construct a KnowledgeBase from KbConfig."""
        return cls(
            db_path=config.db_path,
            encrypted=config.encrypted,
            encryption_key=encryption_key,
            keyring_service=config.keyring_service,
            keyring_key_username=config.keyring_key_username,
            keyring_backend=keyring_backend,
            encoder=encoder,
            embedding_dim=config.embedding_dim,
            minilm_model_name=config.minilm_model_name,
            minilm_cache_dir=config.minilm_cache_dir,
            fts_weight=config.fts_weight,
            vector_weight=config.vector_weight,
        )

    @property
    def db_path(self) -> Path:
        """Filesystem path to the SQLite/SQLCipher database."""
        return self._db_path

    @property
    def is_encrypted(self) -> bool:
        """True when backed by SQLCipher encryption."""
        return self._encrypted

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unmatched (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    raw_transcript TEXT NOT NULL,
                    normalized_transcript TEXT NOT NULL,
                    prev_hash TEXT NOT NULL DEFAULT '',
                    record_hash TEXT NOT NULL DEFAULT ''
                )
                """
            )
            unmatched_cols = {
                str(r[1])
                for r in self._conn.execute("PRAGMA table_info(unmatched)").fetchall()
            }
            if "prev_hash" not in unmatched_cols:
                self._conn.execute(
                    "ALTER TABLE unmatched ADD COLUMN prev_hash TEXT NOT NULL DEFAULT ''"
                )
            if "record_hash" not in unmatched_cols:
                self._conn.execute(
                    "ALTER TABLE unmatched ADD COLUMN record_hash TEXT NOT NULL DEFAULT ''"
                )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    content, content='notes', content_rowid='id'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
                    INSERT INTO notes_fts(rowid, content) VALUES (new.id, new.content);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
                    INSERT INTO notes_fts(notes_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
                    INSERT INTO notes_fts(notes_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO notes_fts(rowid, content) VALUES (new.id, new.content);
                END
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                    content, content='facts', content_rowid='id'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
                    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
                END
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    task TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    completed_at TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS todos_fts USING fts5(
                    task, content='todos', content_rowid='id'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS todos_ai AFTER INSERT ON todos BEGIN
                    INSERT INTO todos_fts(rowid, task) VALUES (new.id, new.task);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS todos_ad AFTER DELETE ON todos BEGIN
                    INSERT INTO todos_fts(todos_fts, rowid, task)
                    VALUES ('delete', old.id, old.task);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS todos_au AFTER UPDATE ON todos BEGIN
                    INSERT INTO todos_fts(todos_fts, rowid, task)
                    VALUES ('delete', old.id, old.task);
                    INSERT INTO todos_fts(rowid, task) VALUES (new.id, new.task);
                END
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    text TEXT NOT NULL,
                    fired INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS web_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    ttl_seconds INTEGER NOT NULL,
                    expires_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            cols = {
                str(r[1])
                for r in self._conn.execute("PRAGMA table_info(web_cache)").fetchall()
            }
            if "expires_at" not in cols:
                self._conn.execute(
                    "ALTER TABLE web_cache ADD COLUMN expires_at TEXT NOT NULL DEFAULT ''"
                )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS web_cache_summary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cache_key TEXT NOT NULL UNIQUE,
                    source_url TEXT NOT NULL,
                    summary_text TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS web_cache_fts USING fts5(
                    summary_text, content='web_cache_summary', content_rowid='id'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS web_cache_summary_ai AFTER INSERT ON web_cache_summary BEGIN
                    INSERT INTO web_cache_fts(rowid, summary_text) VALUES (new.id, new.summary_text);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS web_cache_summary_ad AFTER DELETE ON web_cache_summary BEGIN
                    INSERT INTO web_cache_fts(web_cache_fts, rowid, summary_text)
                    VALUES ('delete', old.id, old.summary_text);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS web_cache_summary_au AFTER UPDATE ON web_cache_summary BEGIN
                    INSERT INTO web_cache_fts(web_cache_fts, rowid, summary_text)
                    VALUES ('delete', old.id, old.summary_text);
                    INSERT INTO web_cache_fts(rowid, summary_text) VALUES (new.id, new.summary_text);
                END
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    file_mtime REAL NOT NULL,
                    indexed_at TEXT NOT NULL,
                    untrusted INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(file_path, chunk_index)
                )
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
                    file_name, content, content='document_chunks', content_rowid='id'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS doc_chunks_ai AFTER INSERT ON document_chunks BEGIN
                    INSERT INTO document_chunks_fts(rowid, file_name, content)
                    VALUES (new.id, new.file_name, new.content);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS doc_chunks_ad AFTER DELETE ON document_chunks BEGIN
                    INSERT INTO document_chunks_fts(document_chunks_fts, rowid, file_name, content)
                    VALUES ('delete', old.id, old.file_name, old.content);
                END
                """
            )
            self._conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS doc_chunks_au AFTER UPDATE ON document_chunks BEGIN
                    INSERT INTO document_chunks_fts(document_chunks_fts, rowid, file_name, content)
                    VALUES ('delete', old.id, old.file_name, old.content);
                    INSERT INTO document_chunks_fts(rowid, file_name, content)
                    VALUES (new.id, new.file_name, new.content);
                END
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_vectors_meta (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT NOT NULL,
                    source_key TEXT NOT NULL,
                    citation TEXT NOT NULL,
                    content TEXT NOT NULL,
                    untrusted INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(source_type, source_key)
                )
                """
            )
            if self._enable_vectors:
                self._conn.execute(
                    f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS kb_vec USING vec0(
                        embedding float[{self._embedding_dim}]
                    )
                    """
                )

    def _get_encoder(self) -> SentenceEncoderBackend | None:
        if not self._enable_vectors:
            return None
        if self._encoder is None:
            self._encoder = get_shared_minilm_encoder(
                model_name=self._minilm_model_name,
                cache_dir=self._minilm_cache_dir,
            )
        return self._encoder

    def _encode_single(self, text: str) -> bytes | None:
        encoder = self._get_encoder()
        if encoder is None:
            return None
        vecs = np.asarray(encoder.encode([text]), dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] == 0:
            return None
        vec = vecs[0]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return np.ascontiguousarray(vec, dtype=np.float32).tobytes()

    def _upsert_vector_locked(
        self,
        *,
        source_type: str,
        source_key: str,
        citation: str,
        content: str,
        untrusted: bool = False,
    ) -> None:
        if not self._enable_vectors or self._encoder is None:
            return
        vec_bytes = self._encode_single(content)
        if vec_bytes is None:
            return
        self._conn.execute(
            """
            INSERT INTO kb_vectors_meta (source_type, source_key, citation, content, untrusted)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_type, source_key) DO UPDATE SET
                citation = excluded.citation,
                content = excluded.content,
                untrusted = excluded.untrusted
            """,
            (source_type, source_key, citation, content, 1 if untrusted else 0),
        )
        row = self._conn.execute(
            "SELECT id FROM kb_vectors_meta WHERE source_type = ? AND source_key = ?",
            (source_type, source_key),
        ).fetchone()
        if row is not None:
            vec_id = int(row[0])
            self._conn.execute("DELETE FROM kb_vec WHERE rowid = ?", (vec_id,))
            self._conn.execute(
                "INSERT INTO kb_vec(rowid, embedding) VALUES (?, ?)",
                (vec_id, vec_bytes),
            )

    def _delete_vector_locked(self, source_type: str, source_key: str) -> None:
        row = self._conn.execute(
            "SELECT id FROM kb_vectors_meta WHERE source_type = ? AND source_key = ?",
            (source_type, source_key),
        ).fetchone()
        if row is not None:
            vec_id = int(row[0])
            if self._enable_vectors:
                self._conn.execute("DELETE FROM kb_vec WHERE rowid = ?", (vec_id,))
            self._conn.execute("DELETE FROM kb_vectors_meta WHERE id = ?", (vec_id,))

    def reindex_vectors(self) -> int:
        """Compute and store embeddings for any unindexed notes, facts, tasks, web_cache, and chunks."""
        if not self._enable_vectors:
            return 0
        encoder = self._get_encoder()
        if encoder is None:
            return 0

        candidates: list[tuple[str, str, str, str, bool]] = []
        with self._lock:
            existing = {
                (str(r[0]), str(r[1]), str(r[2]))
                for r in self._conn.execute(
                    "SELECT source_type, source_key, content FROM kb_vectors_meta"
                ).fetchall()
            }
            for r in self._conn.execute("SELECT id, content FROM notes").fetchall():
                item = ("note", str(r[0]), f"note #{r[0]}", str(r[1]), False)
                if (item[0], item[1], item[3]) not in existing:
                    candidates.append(item)
            for r in self._conn.execute("SELECT id, content FROM facts").fetchall():
                item = ("fact", str(r[0]), f"remembered fact #{r[0]}", str(r[1]), False)
                if (item[0], item[1], item[3]) not in existing:
                    candidates.append(item)
            for r in self._conn.execute("SELECT id, task FROM todos").fetchall():
                item = ("task", str(r[0]), f"task #{r[0]}", str(r[1]), False)
                if (item[0], item[1], item[3]) not in existing:
                    candidates.append(item)
            for r in self._conn.execute(
                "SELECT cache_key, source_url, summary_text FROM web_cache_summary"
            ).fetchall():
                item = ("web_cache", str(r[0]), f"cached web ({r[1]})", str(r[2]), True)
                if (item[0], item[1], item[3]) not in existing:
                    candidates.append(item)
            for r in self._conn.execute(
                "SELECT id, file_name, chunk_index, content FROM document_chunks"
            ).fetchall():
                item = (
                    "document",
                    str(r[0]),
                    f"file '{r[1]}' (chunk {int(r[2]) + 1})",
                    str(r[3]),
                    True,
                )
                if (item[0], item[1], item[3]) not in existing:
                    candidates.append(item)

        if not candidates:
            return 0

        texts = [c[3] for c in candidates]
        vecs = np.asarray(encoder.encode(texts), dtype=np.float32)
        indexed = 0
        with self._lock, self._conn:
            for idx, (src_type, src_key, citation, content, untrusted) in enumerate(candidates):
                if idx >= vecs.shape[0]:
                    break
                vec = vecs[idx]
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec = vec / norm
                vec_bytes = np.ascontiguousarray(vec, dtype=np.float32).tobytes()
                self._conn.execute(
                    """
                    INSERT INTO kb_vectors_meta (source_type, source_key, citation, content, untrusted)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source_type, source_key) DO UPDATE SET
                        citation = excluded.citation,
                        content = excluded.content,
                        untrusted = excluded.untrusted
                    """,
                    (src_type, src_key, citation, content, 1 if untrusted else 0),
                )
                row = self._conn.execute(
                    "SELECT id FROM kb_vectors_meta WHERE source_type = ? AND source_key = ?",
                    (src_type, src_key),
                ).fetchone()
                if row is not None:
                    vec_id = int(row[0])
                    self._conn.execute("DELETE FROM kb_vec WHERE rowid = ?", (vec_id,))
                    self._conn.execute(
                        "INSERT INTO kb_vec(rowid, embedding) VALUES (?, ?)",
                        (vec_id, vec_bytes),
                    )
                    indexed += 1
        return indexed

    # ------------------------------------------------------------------
    # Hash-chained unmatched transcript log
    # ------------------------------------------------------------------
    def _latest_unmatched_hash_locked(self) -> str:
        row = self._conn.execute(
            "SELECT record_hash FROM unmatched ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None or not str(row[0]).strip():
            return GENESIS_UNMATCHED_HASH
        return str(row[0]).strip()

    def backfill_unmatched_hashes(self) -> int:
        """Backfill prev_hash and record_hash across any legacy unmatched rows."""
        updated = 0
        with self._lock, self._conn:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, raw_transcript, normalized_transcript, prev_hash, record_hash
                FROM unmatched
                ORDER BY id ASC
                """
            ).fetchall()
            prev = GENESIS_UNMATCHED_HASH
            for row in rows:
                row_id = int(row[0])
                ts = str(row[1])
                raw = str(row[2])
                norm = str(row[3])
                rec_hash = _compute_unmatched_hash(
                    timestamp=ts,
                    raw_transcript=raw,
                    normalized_transcript=norm,
                    prev_hash=prev,
                )
                if str(row[4]) != prev or str(row[5]) != rec_hash:
                    self._conn.execute(
                        "UPDATE unmatched SET prev_hash = ?, record_hash = ? WHERE id = ?",
                        (prev, rec_hash, row_id),
                    )
                    updated += 1
                prev = rec_hash
        return updated

    def verify_unmatched_chain(self) -> UnmatchedChainResult:
        """Verify SHA-256 chain integrity across all rows in unmatched."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, raw_transcript, normalized_transcript, prev_hash, record_hash
                FROM unmatched
                ORDER BY id ASC
                """
            ).fetchall()
        expected_prev = GENESIS_UNMATCHED_HASH
        checked = 0
        for row in rows:
            row_id = int(row[0])
            prev = str(row[4])
            rec_hash = str(row[5])
            if prev != expected_prev:
                return UnmatchedChainResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"prev_hash mismatch at unmatched id={row_id}.",
                    failed_id=row_id,
                )
            expected_hash = _compute_unmatched_hash(
                timestamp=str(row[1]),
                raw_transcript=str(row[2]),
                normalized_transcript=str(row[3]),
                prev_hash=expected_prev,
            )
            if rec_hash != expected_hash:
                return UnmatchedChainResult(
                    valid=False,
                    entries_checked=checked,
                    error=f"record_hash mismatch at unmatched id={row_id}.",
                    failed_id=row_id,
                )
            expected_prev = rec_hash
            checked += 1
        return UnmatchedChainResult(valid=True, entries_checked=checked)

    def log_unmatched(
        self,
        raw_transcript: str,
        normalized_transcript: str = "",
        timestamp: str | None = None,
    ) -> int:
        """Append an unmatched transcript chained with SHA-256."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            prev_hash = self._latest_unmatched_hash_locked()
            rec_hash = _compute_unmatched_hash(
                timestamp=ts,
                raw_transcript=raw_transcript,
                normalized_transcript=normalized_transcript,
                prev_hash=prev_hash,
            )
            cursor = self._conn.execute(
                """
                INSERT INTO unmatched (
                    timestamp, raw_transcript, normalized_transcript, prev_hash, record_hash
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, raw_transcript, normalized_transcript, prev_hash, rec_hash),
            )
            return int(cursor.lastrowid)

    def list_unmatched(self, limit: int = 50) -> list[UnmatchedRecord]:
        """Return most recent unmatched transcripts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, raw_transcript, normalized_transcript, prev_hash, record_hash
                FROM unmatched
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            UnmatchedRecord(
                id=int(row[0]),
                timestamp=str(row[1]),
                raw_transcript=str(row[2]),
                normalized_transcript=str(row[3]),
                prev_hash=str(row[4]),
                record_hash=str(row[5]),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Notes & Personal Facts
    # ------------------------------------------------------------------
    def add_note(self, content: str, created_at: str | None = None) -> int:
        """Save a personal note and index it in FTS5 (+ vector if encoder active)."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Note content cannot be empty")
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO notes (created_at, content) VALUES (?, ?)",
                (ts, cleaned),
            )
            note_id = int(cursor.lastrowid)
            self._upsert_vector_locked(
                source_type="note",
                source_key=str(note_id),
                citation=f"note #{note_id}",
                content=cleaned,
                untrusted=False,
            )
            return note_id

    def list_notes(self, limit: int = 10) -> list[NoteRecord]:
        """Return the most recent saved notes."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, created_at, content FROM notes ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            NoteRecord(id=int(r[0]), created_at=str(r[1]), content=str(r[2]))
            for r in rows
        ]

    def search_notes(self, query: str, limit: int = 10) -> list[NoteRecord]:
        """Search notes via FTS5 with safe query tokenization."""
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return self.list_notes(limit=limit)
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT n.id, n.created_at, n.content
                FROM notes_fts f
                JOIN notes n ON n.id = f.rowid
                WHERE notes_fts MATCH ?
                ORDER BY bm25(notes_fts), n.id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [
            NoteRecord(id=int(r[0]), created_at=str(r[1]), content=str(r[2]))
            for r in rows
        ]

    def delete_note(self, note_id: int) -> bool:
        """Delete a note by ID (and remove any vector index row)."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            if cursor.rowcount > 0:
                self._delete_vector_locked("note", str(note_id))
                return True
            return False

    def add_fact(self, content: str, created_at: str | None = None) -> int:
        """Save a remembered personal fact and index it in FTS5 (+ vector if encoder active)."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Fact content cannot be empty")
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO facts (created_at, content) VALUES (?, ?)",
                (ts, cleaned),
            )
            fact_id = int(cursor.lastrowid)
            self._upsert_vector_locked(
                source_type="fact",
                source_key=str(fact_id),
                citation=f"remembered fact #{fact_id}",
                content=cleaned,
                untrusted=False,
            )
            return fact_id

    def list_facts(self, limit: int = 20) -> list[FactRecord]:
        """Return the most recent remembered personal facts."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, created_at, content FROM facts ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            FactRecord(id=int(r[0]), created_at=str(r[1]), content=str(r[2]))
            for r in rows
        ]

    def search_facts(self, query: str, limit: int = 10) -> list[FactRecord]:
        """Search remembered facts via FTS5."""
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return self.list_facts(limit=limit)
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT fa.id, fa.created_at, fa.content
                FROM facts_fts f
                JOIN facts fa ON fa.id = f.rowid
                WHERE facts_fts MATCH ?
                ORDER BY bm25(facts_fts), fa.id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [
            FactRecord(id=int(r[0]), created_at=str(r[1]), content=str(r[2]))
            for r in rows
        ]

    def delete_fact(self, fact_id: int) -> bool:
        """Delete a remembered fact by ID and clean up its vector entry."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            if cursor.rowcount > 0:
                self._delete_vector_locked("fact", str(fact_id))
                return True
            return False

    # ------------------------------------------------------------------
    # To-dos & Reminders
    # ------------------------------------------------------------------
    def add_todo(self, task: str, created_at: str | None = None) -> int:
        """Add an open task to the to-do list."""
        cleaned = task.strip()
        if not cleaned:
            raise ValueError("To-do task cannot be empty")
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO todos (created_at, task, done) VALUES (?, ?, 0)",
                (ts, cleaned),
            )
            todo_id = int(cursor.lastrowid)
            self._upsert_vector_locked(
                source_type="task",
                source_key=str(todo_id),
                citation=f"task #{todo_id}",
                content=cleaned,
                untrusted=False,
            )
            return todo_id

    def list_todos(
        self, include_done: bool = False, limit: int = 20
    ) -> list[TodoRecord]:
        """Return to-do items, defaulting to open items."""
        query = (
            "SELECT id, created_at, task, done, completed_at FROM todos "
            + ("" if include_done else "WHERE done = 0 ")
            + "ORDER BY id ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(query, (limit,)).fetchall()
        return [
            TodoRecord(
                id=int(r[0]),
                created_at=str(r[1]),
                task=str(r[2]),
                done=bool(r[3]),
                completed_at=str(r[4]) if r[4] is not None else None,
            )
            for r in rows
        ]

    def search_todos(self, query: str, limit: int = 10) -> list[TodoRecord]:
        """Search tasks via FTS5."""
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return self.list_todos(include_done=True, limit=limit)
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT t.id, t.created_at, t.task, t.done, t.completed_at
                FROM todos_fts f
                JOIN todos t ON t.id = f.rowid
                WHERE todos_fts MATCH ?
                ORDER BY bm25(todos_fts), t.id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [
            TodoRecord(
                id=int(r[0]),
                created_at=str(r[1]),
                task=str(r[2]),
                done=bool(r[3]),
                completed_at=str(r[4]) if r[4] is not None else None,
            )
            for r in rows
        ]

    def complete_todo(self, target: str | int) -> TodoRecord | None:
        """Mark a to-do item complete by numeric ID or substring match."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            row: tuple[Any, ...] | None = None
            target_str = str(target).strip()
            if isinstance(target, int) or target_str.isdigit():
                row = self._conn.execute(
                    "SELECT id, created_at, task, done, completed_at FROM todos WHERE id = ?",
                    (int(target_str),),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT id, created_at, task, done, completed_at
                    FROM todos
                    WHERE done = 0 AND LOWER(task) LIKE LOWER(?)
                    ORDER BY id ASC
                    LIMIT 1
                    """,
                    (f"%{target_str}%",),
                ).fetchone()
            if row is None:
                return None
            todo_id = int(row[0])
            self._conn.execute(
                "UPDATE todos SET done = 1, completed_at = ? WHERE id = ?",
                (now, todo_id),
            )
        return TodoRecord(
            id=todo_id,
            created_at=str(row[1]),
            task=str(row[2]),
            done=True,
            completed_at=now,
        )

    def delete_todo(self, todo_id: int) -> bool:
        """Delete a to-do item by ID."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
            if cursor.rowcount > 0:
                self._delete_vector_locked("task", str(todo_id))
                return True
            return False

    def reopen_todo(self, todo_id: int) -> bool:
        """Reopen a completed to-do item by ID."""
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE todos SET done = 0, completed_at = NULL WHERE id = ?",
                (todo_id,),
            )
            return cursor.rowcount > 0

    def get_todo(self, todo_id: int) -> TodoRecord | None:
        """Return a single to-do record by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, created_at, task, done, completed_at FROM todos WHERE id = ?",
                (todo_id,),
            ).fetchone()
        if row is None:
            return None
        return TodoRecord(
            id=int(row[0]),
            created_at=str(row[1]),
            task=str(row[2]),
            done=bool(row[3]),
            completed_at=str(row[4]) if row[4] is not None else None,
        )

    def add_reminder(
        self, text: str, due_at: str, created_at: str | None = None
    ) -> int:
        """Persist a scheduled reminder."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Reminder text cannot be empty")
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO reminders (created_at, due_at, text, fired) VALUES (?, ?, ?, 0)",
                (ts, due_at, cleaned),
            )
            return int(cursor.lastrowid)

    def list_reminders(
        self, include_fired: bool = False, limit: int = 20
    ) -> list[ReminderRecord]:
        """Return reminders ordered by due timestamp."""
        query = (
            "SELECT id, created_at, due_at, text, fired FROM reminders "
            + ("" if include_fired else "WHERE fired = 0 ")
            + "ORDER BY due_at ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(query, (limit,)).fetchall()
        return [
            ReminderRecord(
                id=int(r[0]),
                created_at=str(r[1]),
                due_at=str(r[2]),
                text=str(r[3]),
                fired=bool(r[4]),
            )
            for r in rows
        ]

    def mark_reminder_fired(self, reminder_id: int) -> bool:
        """Mark a reminder as fired; returns True if updated."""
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE reminders SET fired = 1 WHERE id = ?",
                (reminder_id,),
            )
            return cursor.rowcount > 0

    def delete_reminder(self, reminder_id: int) -> bool:
        """Delete a reminder by ID."""
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Document Chunks
    # ------------------------------------------------------------------
    def replace_document_chunks(
        self,
        *,
        file_path: Path | str,
        file_name: str,
        chunks: list[str],
        file_mtime: float,
        indexed_at: str | None = None,
    ) -> list[int]:
        """Replace all chunks for file_path, storing chunks as untrusted data."""
        norm_path = str(file_path)
        ts = indexed_at or datetime.now(timezone.utc).isoformat()
        inserted_ids: list[int] = []
        with self._lock, self._conn:
            old_rows = self._conn.execute(
                "SELECT id FROM document_chunks WHERE file_path = ?",
                (norm_path,),
            ).fetchall()
            for r in old_rows:
                self._delete_vector_locked("document", str(r[0]))
            self._conn.execute("DELETE FROM document_chunks WHERE file_path = ?", (norm_path,))

            for idx, chunk in enumerate(chunks):
                clean = chunk.strip()
                if not clean:
                    continue
                cursor = self._conn.execute(
                    """
                    INSERT INTO document_chunks (
                        file_path, file_name, chunk_index, content, file_mtime, indexed_at, untrusted
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 1)
                    """,
                    (norm_path, file_name, idx, clean, float(file_mtime), ts),
                )
                chunk_id = int(cursor.lastrowid)
                inserted_ids.append(chunk_id)
                self._upsert_vector_locked(
                    source_type="document",
                    source_key=str(chunk_id),
                    citation=f"file '{file_name}' (chunk {idx + 1})",
                    content=clean,
                    untrusted=True,
                )
        return inserted_ids

    def list_indexed_documents(self) -> list[tuple[str, str, int]]:
        """Return (file_name, file_path, chunk_count) for indexed documents."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT file_name, file_path, COUNT(*)
                FROM document_chunks
                GROUP BY file_path, file_name
                ORDER BY file_name ASC
                """
            ).fetchall()
        return [(str(r[0]), str(r[1]), int(r[2])) for r in rows]

    def search_document_chunks(self, query: str, limit: int = 10) -> list[DocumentChunkRecord]:
        """Search indexed document chunks via FTS5."""
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.id, d.file_path, d.file_name, d.chunk_index, d.content, d.file_mtime, d.indexed_at, d.untrusted
                FROM document_chunks_fts f
                JOIN document_chunks d ON d.id = f.rowid
                WHERE document_chunks_fts MATCH ?
                ORDER BY bm25(document_chunks_fts), d.id ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [
            DocumentChunkRecord(
                id=int(r[0]),
                file_path=str(r[1]),
                file_name=str(r[2]),
                chunk_index=int(r[3]),
                content=str(r[4]),
                file_mtime=float(r[5]),
                indexed_at=str(r[6]),
                untrusted=bool(r[7]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Web Cache & Preferences
    # ------------------------------------------------------------------
    def set_web_cache(
        self,
        cache_key: str,
        source_url: str,
        payload: dict[str, Any],
        ttl_seconds: int,
        fetched_at: str | None = None,
        expires_at: str | None = None,
    ) -> WebCacheEntry:
        """Upsert a cached web payload and update its searchable FTS5/vector summary."""
        fetched_dt = (
            datetime.fromisoformat(fetched_at)
            if fetched_at
            else datetime.now(timezone.utc)
        )
        if fetched_dt.tzinfo is None:
            fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
        ttl_int = max(0, int(ttl_seconds))
        ts = fetched_dt.isoformat()
        exp_ts = expires_at or (fetched_dt + timedelta(seconds=ttl_int)).isoformat()
        payload_json = json.dumps(payload, ensure_ascii=False)
        summary_text = _summarize_web_payload(cache_key, source_url, payload)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO web_cache (
                    cache_key, source_url, fetched_at, ttl_seconds, expires_at, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source_url = excluded.source_url,
                    fetched_at = excluded.fetched_at,
                    ttl_seconds = excluded.ttl_seconds,
                    expires_at = excluded.expires_at,
                    payload_json = excluded.payload_json
                """,
                (cache_key, source_url, ts, ttl_int, exp_ts, payload_json),
            )
            self._conn.execute(
                """
                INSERT INTO web_cache_summary (cache_key, source_url, summary_text)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source_url = excluded.source_url,
                    summary_text = excluded.summary_text
                """,
                (cache_key, source_url, summary_text),
            )
            self._upsert_vector_locked(
                source_type="web_cache",
                source_key=cache_key,
                citation=f"cached web ({source_url})",
                content=summary_text,
                untrusted=True,
            )
        return WebCacheEntry(
            cache_key=cache_key,
            source_url=source_url,
            fetched_at=ts,
            ttl_seconds=ttl_int,
            expires_at=exp_ts,
            payload=dict(payload),
        )

    def _row_to_web_cache(self, row: tuple[Any, ...]) -> WebCacheEntry:
        fetched_str = str(row[2])
        ttl_int = int(row[3])
        exp_str = str(row[4]).strip() if row[4] is not None else ""
        if not exp_str:
            fetched_dt = datetime.fromisoformat(fetched_str)
            if fetched_dt.tzinfo is None:
                fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
            exp_str = (fetched_dt + timedelta(seconds=ttl_int)).isoformat()
        return WebCacheEntry(
            cache_key=str(row[0]),
            source_url=str(row[1]),
            fetched_at=fetched_str,
            ttl_seconds=ttl_int,
            expires_at=exp_str,
            payload=json.loads(str(row[5])),
        )

    def get_web_cache(self, cache_key: str) -> WebCacheEntry | None:
        """Retrieve a cached web entry (even if expired, for offline reporting/fallback)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT cache_key, source_url, fetched_at, ttl_seconds, expires_at, payload_json
                FROM web_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_web_cache(row)

    def list_web_cache(self, limit: int = 50) -> list[WebCacheEntry]:
        """List stored web_cache entries ordered by most recently fetched."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT cache_key, source_url, fetched_at, ttl_seconds, expires_at, payload_json
                FROM web_cache
                ORDER BY fetched_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_web_cache(r) for r in rows]

    def delete_web_cache(self, cache_key: str) -> bool:
        """Delete a single cache entry and its summary/vector index rows."""
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM web_cache WHERE cache_key = ?", (cache_key,)
            )
            self._conn.execute(
                "DELETE FROM web_cache_summary WHERE cache_key = ?", (cache_key,)
            )
            self._delete_vector_locked("web_cache", cache_key)
            return cursor.rowcount > 0

    def search_web_cache(self, query: str, limit: int = 10) -> list[KnowledgeHit]:
        """Search cached web summaries via FTS5."""
        tokens = _FTS_TOKEN_RE.findall(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT w.cache_key, w.source_url, w.summary_text
                FROM web_cache_fts f
                JOIN web_cache_summary w ON w.id = f.rowid
                WHERE web_cache_fts MATCH ?
                ORDER BY bm25(web_cache_fts), w.id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [
            KnowledgeHit(
                source_type="web_cache",
                source_key=str(r[0]),
                citation=f"cached web ({r[1]})",
                content=str(r[2]),
                score=1.0,
                untrusted=True,
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Hybrid Search (FTS5 + sqlite-vec RRF Merge)
    # ------------------------------------------------------------------
    def hybrid_search(
        self,
        query: str,
        *,
        limit: int = 5,
        use_vectors: bool = True,
    ) -> list[KnowledgeHit]:
        """Merge FTS5 keyword hits across all KB tables with sqlite-vec semantic matches."""
        cleaned = query.strip()
        if not cleaned:
            return []

        fts_candidates: list[KnowledgeHit] = []
        for note in self.search_notes(cleaned, limit=limit):
            fts_candidates.append(
                KnowledgeHit("note", str(note.id), f"note #{note.id}", note.content, 1.0, False)
            )
        for fact in self.search_facts(cleaned, limit=limit):
            fts_candidates.append(
                KnowledgeHit(
                    "fact",
                    str(fact.id),
                    f"remembered fact #{fact.id}",
                    fact.content,
                    1.0,
                    False,
                )
            )
        for todo in self.search_todos(cleaned, limit=limit):
            status = "done" if todo.done else "open"
            fts_candidates.append(
                KnowledgeHit(
                    "task",
                    str(todo.id),
                    f"task #{todo.id} ({status})",
                    todo.task,
                    1.0,
                    False,
                )
            )
        for chunk in self.search_document_chunks(cleaned, limit=limit):
            fts_candidates.append(
                KnowledgeHit(
                    "document",
                    str(chunk.id),
                    f"file '{chunk.file_name}' (chunk {chunk.chunk_index + 1})",
                    chunk.content,
                    1.0,
                    True,
                )
            )
        fts_candidates.extend(self.search_web_cache(cleaned, limit=limit))

        vec_candidates: list[KnowledgeHit] = []
        if use_vectors and self._enable_vectors:
            self.reindex_vectors()
            q_bytes = self._encode_single(cleaned)
            if q_bytes is not None:
                with self._lock:
                    total_vecs = int(
                        self._conn.execute("SELECT COUNT(*) FROM kb_vectors_meta").fetchone()[0]
                    )
                    if total_vecs > 0:
                        k_val = min(total_vecs, max(limit * 3, 10))
                        rows = self._conn.execute(
                            """
                            SELECT m.source_type, m.source_key, m.citation, m.content, m.untrusted, v.distance
                            FROM kb_vec v
                            JOIN kb_vectors_meta m ON m.id = v.rowid
                            WHERE v.embedding MATCH ? AND k = ?
                            ORDER BY v.distance ASC
                            """,
                            (q_bytes, k_val),
                        ).fetchall()
                        for r in rows:
                            dist = float(r[5])
                            cos_sim = max(0.0, min(1.0, 1.0 - (dist * dist) / 2.0))
                            if cos_sim > 0.15:
                                vec_candidates.append(
                                    KnowledgeHit(
                                        source_type=str(r[0]),
                                        source_key=str(r[1]),
                                        citation=str(r[2]),
                                        content=str(r[3]),
                                        score=cos_sim,
                                        untrusted=bool(r[4]),
                                    )
                                )

        # Merge FTS5 + vector results with weighted Reciprocal Rank Fusion
        rrf_k = 60.0
        merged_scores: dict[tuple[str, str], float] = {}
        merged_hits: dict[tuple[str, str], KnowledgeHit] = {}

        for rank, hit in enumerate(fts_candidates):
            key = (hit.source_type, hit.source_key)
            merged_scores[key] = merged_scores.get(key, 0.0) + self._fts_weight / (rrf_k + rank + 1)
            merged_hits.setdefault(key, hit)

        for rank, hit in enumerate(vec_candidates):
            key = (hit.source_type, hit.source_key)
            vec_contrib = self._vector_weight * ((1.0 / (rrf_k + rank + 1)) + hit.score * 0.05)
            merged_scores[key] = merged_scores.get(key, 0.0) + vec_contrib
            merged_hits.setdefault(key, hit)

        ranked = sorted(merged_scores.items(), key=lambda kv: kv[1], reverse=True)
        return [
            KnowledgeHit(
                source_type=merged_hits[key].source_type,
                source_key=merged_hits[key].source_key,
                citation=merged_hits[key].citation,
                content=merged_hits[key].content,
                score=round(score, 6),
                untrusted=merged_hits[key].untrusted,
            )
            for key, score in ranked[:limit]
        ]

    # ------------------------------------------------------------------
    # Preferences & Lifecycle
    # ------------------------------------------------------------------
    def set_preference(self, key: str, value: str, updated_at: str | None = None) -> None:
        """Store or update an owner preference (e.g. 'city', 'currency')."""
        clean_key = key.strip().lower()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("Preference key and value cannot be empty.")
        ts = updated_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (clean_key, clean_val, ts),
            )

    def get_preference(self, key: str, default: str | None = None) -> str | None:
        """Return saved preference value or default if not set."""
        clean_key = key.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM preferences WHERE key = ?",
                (clean_key,),
            ).fetchone()
        return str(row[0]) if row is not None else default

    def close(self) -> None:
        """Close the SQLite/SQLCipher connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
