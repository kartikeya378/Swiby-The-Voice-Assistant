"""Migrate Swiby's plaintext SQLite KB to an OS-keyring-keyed SQLCipher database."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from kb.store import KnowledgeBase, get_or_create_kb_key
from security.speaker_id import KeyringBackend

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

_COPY_TABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("unmatched", ("id", "timestamp", "raw_transcript", "normalized_transcript", "prev_hash", "record_hash")),
    ("notes", ("id", "created_at", "content")),
    ("facts", ("id", "created_at", "content")),
    ("todos", ("id", "created_at", "task", "done", "completed_at")),
    ("reminders", ("id", "created_at", "due_at", "text", "fired")),
    ("web_cache", ("cache_key", "source_url", "fetched_at", "ttl_seconds", "expires_at", "payload_json")),
    ("web_cache_summary", ("id", "cache_key", "source_url", "summary_text")),
    (
        "document_chunks",
        ("id", "file_path", "file_name", "chunk_index", "content", "file_mtime", "indexed_at", "untrusted"),
    ),
    ("preferences", ("key", "value", "updated_at")),
)


@dataclass(frozen=True)
class MigrationReport:
    """Verification details produced by migrate_kb_to_sqlcipher."""

    source_path: Path
    backup_path: Path
    target_path: Path
    row_counts: dict[str, int]
    unmatched_chain_valid: bool
    plaintext_rejected: bool


def _is_plaintext_sqlite(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        return True
    except sqlite3.DatabaseError:
        return False
    finally:
        conn.close()


def _create_plaintext_backup(db_path: Path, backup_path: Path) -> None:
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(backup_path))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def _set_settings_encrypted_flag(config_path: Path) -> None:
    if not config_path.is_file():
        return
    raw_text = config_path.read_text(encoding="utf-8")
    updated = raw_text.replace("  encrypted: false", "  encrypted: true", 1)
    if updated != raw_text:
        config_path.write_text(updated, encoding="utf-8")


def migrate_kb(
    db_path: Path,
    *,
    keyring_service: str = "swiby.kb",
    keyring_username: str = "kb_sqlcipher_key",
    keyring_backend: KeyringBackend | None = None,
    backup_dir: Path | None = None,
    config_path: Path | None = None,
    update_config: bool = False,
) -> MigrationReport:
    """Back up plaintext KB, migrate rows & hash chains to SQLCipher, verify, and swap."""
    resolved_db = db_path.resolve()
    if not resolved_db.is_file():
        raise FileNotFoundError(f"KB database not found: {resolved_db}")

    key = get_or_create_kb_key(
        service_name=keyring_service,
        username=keyring_username,
        keyring_backend=keyring_backend,
    )

    if not _is_plaintext_sqlite(resolved_db):
        raise ValueError(
            f"Database '{resolved_db}' is not a readable plaintext SQLite file (may already be encrypted)."
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bak_parent = backup_dir.resolve() if backup_dir is not None else resolved_db.parent
    backup_path = bak_parent / f"{resolved_db.name}.pre_sqlcipher.{stamp}.bak"
    _create_plaintext_backup(resolved_db, backup_path)

    # Upgrade/read backup copy cleanly and backfill SHA-256 chain on unmatched transcripts
    with KnowledgeBase(backup_path, encrypted=False, enable_vectors=False) as src_kb:
        src_kb.backfill_unmatched_hashes()
        source_chain = src_kb.verify_unmatched_chain()
        if not source_chain.valid:
            raise ValueError(f"Source unmatched chain verification failed: {source_chain.error}")

        tmp_encrypted = resolved_db.with_suffix(".sqlcipher.tmp")
        if tmp_encrypted.exists():
            tmp_encrypted.unlink()

        row_counts: dict[str, int] = {}
        with KnowledgeBase(
            tmp_encrypted,
            encrypted=True,
            encryption_key=key,
            keyring_service=keyring_service,
            keyring_key_username=keyring_username,
            keyring_backend=keyring_backend,
            enable_vectors=True,
        ) as dst_kb:
            with src_kb._lock, dst_kb._lock, dst_kb._conn:
                for table, cols in _COPY_TABLES:
                    col_list = ", ".join(cols)
                    placeholders = ", ".join("?" for _ in cols)
                    rows = src_kb._conn.execute(f"SELECT {col_list} FROM {table}").fetchall()
                    if rows:
                        dst_kb._conn.executemany(
                            f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})",
                            rows,
                        )
                    row_counts[table] = len(rows)

    # Verification step 1: encrypted DB rejects standard plaintext sqlite3
    plaintext_rejected = _is_plaintext_sqlite(tmp_encrypted) is False
    if not plaintext_rejected:
        tmp_encrypted.unlink(missing_ok=True)
        raise RuntimeError("Migration verification failed: target database is readable without key!")

    # Verification step 2: row counts and unmatched SHA-256 chain match via SQLCipher + keyring key
    with KnowledgeBase(
        tmp_encrypted,
        encrypted=True,
        encryption_key=key,
        keyring_service=keyring_service,
        keyring_key_username=keyring_username,
        keyring_backend=keyring_backend,
        enable_vectors=True,
    ) as verify_kb:
        for table, expected_count in row_counts.items():
            actual_count = int(
                verify_kb._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            )
            if actual_count != expected_count:
                raise RuntimeError(
                    f"Migration verification mismatch on '{table}': {actual_count} != {expected_count}"
                )
        chain_res = verify_kb.verify_unmatched_chain()
        if not chain_res.valid:
            raise RuntimeError(f"Migrated unmatched chain invalid: {chain_res.error}")

    os.replace(tmp_encrypted, resolved_db)
    for suffix in ("-wal", "-shm"):
        side = Path(str(resolved_db) + suffix)
        if side.exists():
            side.unlink()

    if update_config and config_path is not None:
        _set_settings_encrypted_flag(config_path.resolve())

    return MigrationReport(
        source_path=resolved_db,
        backup_path=backup_path,
        target_path=resolved_db,
        row_counts=row_counts,
        unmatched_chain_valid=True,
        plaintext_rejected=plaintext_rejected,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate Swiby KB to SQLCipher encryption")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to settings.yaml")
    parser.add_argument("--db", type=Path, default=None, help="Override KB database path")
    parser.add_argument("--backup-dir", type=Path, default=None, help="Optional backup folder")
    parser.add_argument(
        "--update-config",
        action="store_true",
        help="Set kb.encrypted: true in settings.yaml after verification",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config(args.config)
    target_db = args.db if args.db is not None else cfg.kb.db_path
    report = migrate_kb(
        target_db,
        keyring_service=cfg.kb.keyring_service,
        keyring_username=cfg.kb.keyring_key_username,
        backup_dir=args.backup_dir,
        config_path=args.config,
        update_config=args.update_config,
    )
    print(f"[Migrate KB] Backup created: {report.backup_path}")
    print(f"[Migrate KB] Encrypted DB verified: {report.target_path}")
    print(f"[Migrate KB] Plaintext rejected: {report.plaintext_rejected} | Unmatched chain valid: {report.unmatched_chain_valid}")
    print(f"[Migrate KB] Row counts: {report.row_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
