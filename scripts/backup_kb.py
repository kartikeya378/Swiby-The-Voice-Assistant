"""Export a verified SQLCipher-encrypted backup of Swiby's knowledge base."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from kb.store import KnowledgeBase, get_or_create_kb_key
from scripts.migrate_kb_to_sqlcipher import _COPY_TABLES, _is_plaintext_sqlite
from security.speaker_id import KeyringBackend

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def export_encrypted_backup(
    db_path: Path,
    *,
    output_path: Path | None = None,
    encrypted_source: bool | None = None,
    keyring_service: str = "swiby.kb",
    keyring_username: str = "kb_sqlcipher_key",
    keyring_backend: KeyringBackend | None = None,
) -> Path:
    """Write a verified SQLCipher-encrypted backup using the OS keyring key."""
    resolved_src = db_path.resolve()
    if not resolved_src.is_file():
        raise FileNotFoundError(f"KB database not found: {resolved_src}")

    key = get_or_create_kb_key(
        service_name=keyring_service,
        username=keyring_username,
        keyring_backend=keyring_backend,
    )
    is_plain = (
        not encrypted_source
        if encrypted_source is not None
        else _is_plaintext_sqlite(resolved_src)
    )

    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = resolved_src.parent / "backups" / f"swiby_backup_{stamp}.db.enc"
    else:
        out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    with KnowledgeBase(
        resolved_src,
        encrypted=not is_plain,
        encryption_key=key,
        keyring_service=keyring_service,
        keyring_key_username=keyring_username,
        keyring_backend=keyring_backend,
        enable_vectors=False,
    ) as src_kb:
        row_counts: dict[str, int] = {}
        with KnowledgeBase(
            out,
            encrypted=True,
            encryption_key=key,
            keyring_service=keyring_service,
            keyring_key_username=keyring_username,
            keyring_backend=keyring_backend,
            enable_vectors=True,
        ) as bak_kb:
            with src_kb._lock, bak_kb._lock, bak_kb._conn:
                for table, cols in _COPY_TABLES:
                    col_list = ", ".join(cols)
                    placeholders = ", ".join("?" for _ in cols)
                    rows = src_kb._conn.execute(f"SELECT {col_list} FROM {table}").fetchall()
                    if rows:
                        bak_kb._conn.executemany(
                            f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})",
                            rows,
                        )
                    row_counts[table] = len(rows)

    # Verify encrypted backup rejects plaintext sqlite3 and opens via SQLCipher key
    if _is_plaintext_sqlite(out):
        out.unlink(missing_ok=True)
        raise RuntimeError("Encrypted backup verification failed: readable as plaintext.")

    with KnowledgeBase(
        out,
        encrypted=True,
        encryption_key=key,
        keyring_service=keyring_service,
        keyring_key_username=keyring_username,
        keyring_backend=keyring_backend,
        enable_vectors=False,
    ) as verify_kb:
        for table, expected in row_counts.items():
            actual = int(verify_kb._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            if actual != expected:
                raise RuntimeError(f"Backup row mismatch on '{table}': {actual} != {expected}")

    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export encrypted backup of Swiby KB")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to settings.yaml")
    parser.add_argument("--db", type=Path, default=None, help="Override source KB path")
    parser.add_argument("--output", type=Path, default=None, help="Output encrypted backup path")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config(args.config)
    src = args.db if args.db is not None else cfg.kb.db_path
    out = export_encrypted_backup(
        src,
        output_path=args.output,
        encrypted_source=cfg.kb.encrypted,
        keyring_service=cfg.kb.keyring_service,
        keyring_username=cfg.kb.keyring_key_username,
    )
    print(f"[Backup KB] Encrypted backup created & verified: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
