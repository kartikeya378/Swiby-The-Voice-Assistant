"""Verify the SHA-256 hash chain of Swiby's append-only audit log."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from security.audit import verify_audit_log

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_AUDIT_LOG = PROJECT_ROOT / "logs" / "audit.jsonl"


def main(log_path: Path | None = None, config_path: Path = DEFAULT_CONFIG_PATH) -> int:
    """Validate hash chain in logs/audit.jsonl and return 0 on success or 1 on failure."""
    target = log_path
    if target is None:
        if config_path.is_file():
            target = load_config(config_path).security.audit_log_path
        else:
            target = DEFAULT_AUDIT_LOG

    result = verify_audit_log(target)
    if result.valid:
        print(f"[Audit] OK: verified {result.entries_checked} record(s) in {target}")
        return 0

    print(
        f"[Audit] FAILED (checked {result.entries_checked}, line {result.failed_line}): {result.error}",
        file=sys.stderr,
    )
    return 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify SHA-256 hash chain in Swiby audit log")
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Path to audit.jsonl (defaults to security.audit_log_path in settings.yaml)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.yaml",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    raise SystemExit(main(log_path=args.log, config_path=args.config))
