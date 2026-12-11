"""Tests for SQLCipher KB encryption, keyring keys, hash-chained unmatched logs, migration, and backup."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Sequence

import numpy as np

from kb.store import KnowledgeBase
from scripts.backup_kb import export_encrypted_backup
from scripts.migrate_kb_to_sqlcipher import migrate_kb
from tests.test_speaker_id import _MemoryKeyring


class _FixedDimEncoder:
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for idx, _ in enumerate(texts):
            v = np.zeros(384, dtype=np.float32)
            v[idx % 384] = 1.0
            rows.append(v)
        return np.stack(rows, axis=0)


def test_unmatched_hash_chain_detects_tampering_and_backfills_legacy_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "swiby.db"
    with KnowledgeBase(db_path) as kb:
        id1 = kb.log_unmatched("raw one", "norm one", timestamp="2026-12-10T01:00:00Z")
        id2 = kb.log_unmatched("raw two", "norm two", timestamp="2026-12-10T01:01:00Z")
        assert kb.verify_unmatched_chain().valid is True

        # Tamper with row 1 directly
        with kb._conn:
            kb._conn.execute("UPDATE unmatched SET raw_transcript = 'tampered' WHERE id = ?", (id1,))
        res = kb.verify_unmatched_chain()
        assert res.valid is False
        assert res.failed_id == id1

        # Backfill restores valid chain across existing rows
        changed = kb.backfill_unmatched_hashes()
        assert changed >= 1
        res2 = kb.verify_unmatched_chain()
        assert res2.valid is True and res2.entries_checked == 2
        assert id2 > id1


def test_sqlcipher_kb_encryption_and_migration_and_backup(tmp_path: Path) -> None:
    keyring = _MemoryKeyring()
    db_path = tmp_path / "data" / "swiby.db"

    # 1. Populate plaintext DB including unhashed legacy unmatched row + notes + facts + todos + web_cache + docs
    with KnowledgeBase(db_path, encrypted=False) as plain_kb:
        plain_kb.add_note("Encrypted migration note")
        plain_kb.add_fact("Owner drinks black coffee")
        plain_kb.add_todo("Verify encrypted backup")
        plain_kb.set_preference("city", "Hyderabad")
        plain_kb.set_web_cache("wiki:sqlite", "https://en.wikipedia.org/wiki/SQLite", {"title": "SQLite"}, 3600)
        plain_kb.replace_document_chunks(
            file_path=tmp_path / "notes.txt",
            file_name="notes.txt",
            chunks=["Chunk one content"],
            file_mtime=1234.0,
        )
        # Simulate legacy unhashed unmatched row
        with plain_kb._conn:
            plain_kb._conn.execute(
                "INSERT INTO unmatched (timestamp, raw_transcript, normalized_transcript, prev_hash, record_hash) "
                "VALUES ('2026-12-10T00:00:00Z', 'legacy raw', 'legacy norm', '', '')"
            )

    # 2. Migrate plaintext DB -> SQLCipher DB
    report = migrate_kb(
        db_path,
        keyring_service="swiby.kb.test",
        keyring_username="kb_key",
        keyring_backend=keyring,
    )
    assert report.backup_path.is_file()
    assert report.plaintext_rejected is True
    assert report.unmatched_chain_valid is True
    assert report.row_counts["notes"] == 1
    assert report.row_counts["facts"] == 1
    assert report.row_counts["document_chunks"] == 1

    # Raw sqlite3 cannot read encrypted DB without key
    raw_conn = sqlite3.connect(str(db_path))
    try:
        import pytest

        with pytest.raises(sqlite3.DatabaseError):
            raw_conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    finally:
        raw_conn.close()

    # 3. Re-open encrypted DB via keyring + run FTS5 + sqlite-vec inside SQLCipher
    with KnowledgeBase(
        db_path,
        encrypted=True,
        keyring_service="swiby.kb.test",
        keyring_key_username="kb_key",
        keyring_backend=keyring,
        encoder=_FixedDimEncoder(),
        embedding_dim=384,
    ) as enc_kb:
        assert enc_kb.verify_unmatched_chain().valid is True
        assert enc_kb.get_preference("city") == "Hyderabad"
        hits = enc_kb.hybrid_search("black coffee", limit=3, use_vectors=True)
        assert any(h.source_type == "fact" for h in hits)

    # 4. Export encrypted backup and verify readability & plaintext rejection
    backup_out = tmp_path / "backups" / "swiby_bak.db.enc"
    created = export_encrypted_backup(
        db_path,
        output_path=backup_out,
        encrypted_source=True,
        keyring_service="swiby.kb.test",
        keyring_username="kb_key",
        keyring_backend=keyring,
    )
    assert created == backup_out.resolve() and created.is_file()
    with KnowledgeBase(
        created,
        encrypted=True,
        keyring_service="swiby.kb.test",
        keyring_key_username="kb_key",
        keyring_backend=keyring,
    ) as restored_kb:
        assert len(restored_kb.list_notes()) == 1
        assert len(restored_kb.list_facts()) == 1
        assert len(restored_kb.list_todos()) == 1
