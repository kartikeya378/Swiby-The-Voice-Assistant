"""Consecutive failed-verification lockout, exponential cooldown, and scrypt secrets."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from typing import Callable

from core.config import SecurityConfig
from security.speaker_id import KeyringBackend, _KeyringAdapter

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_MAXMEM = 32 * 1024 * 1024
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16


def hash_secret(secret: str) -> str:
    """Hash a password or PIN with a random salt using scrypt."""
    cleaned = secret.strip()
    if not cleaned:
        raise ValueError("Secret cannot be empty.")
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.scrypt(
        cleaned.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${digest_b64}"


def verify_secret(secret: str, stored_hash: str) -> bool:
    """Constant-time verification of a password or PIN against a scrypt (or legacy PBKDF2) hash."""
    cleaned = secret.strip()
    if stored_hash.startswith("scrypt$"):
        try:
            _, n_s, r_s, p_s, salt_b64, digest_b64 = stored_hash.split("$", 5)
            n, r, p = int(n_s), int(r_s), int(p_s)
            salt = base64.b64decode(salt_b64.encode("ascii"))
            expected = base64.b64decode(digest_b64.encode("ascii"))
        except (ValueError, TypeError):
            return False

        candidate = hashlib.scrypt(
            cleaned.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected),
        )
        return hmac.compare_digest(candidate, expected)

    if stored_hash.startswith("pbkdf2_sha256$"):
        try:
            _, iter_str, salt_b64, digest_b64 = stored_hash.split("$", 3)
            iterations = int(iter_str)
            salt = base64.b64decode(salt_b64.encode("ascii"))
            expected = base64.b64decode(digest_b64.encode("ascii"))
        except (ValueError, TypeError):
            return False

        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            cleaned.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(candidate, expected)

    return False


class LockoutManager:
    """Tracks failed speaker verifications with exponential cooldowns before hard lockout."""

    def __init__(
        self,
        config: SecurityConfig,
        keyring_backend: KeyringBackend | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._keyring: KeyringBackend = (
            keyring_backend if keyring_backend is not None else _KeyringAdapter()
        )
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._consecutive_failures = 0
        self._cooldown_tier = 0
        self._cooldown_until: float | None = None
        self._hard_locked_out = False

    @property
    def consecutive_failures(self) -> int:
        """Number of consecutive failed speaker verifications."""
        return self._consecutive_failures

    @property
    def cooldown_tier(self) -> int:
        """Current cooldown escalation tier (0 = none triggered yet)."""
        return self._cooldown_tier

    @property
    def max_failures(self) -> int:
        """Maximum allowed consecutive failed verifications before cooldown/lockout."""
        return self._config.max_failed_verifications

    @property
    def is_locked_out(self) -> bool:
        """Return True when exponential cooldown tiers are exhausted and password unlock is required."""
        return self._hard_locked_out

    def cooldown_remaining_s(self) -> float:
        """Seconds remaining in the active exponential cooldown window, or 0.0."""
        if self._cooldown_until is None:
            return 0.0
        remaining = self._cooldown_until - self._clock()
        if remaining <= 0.0:
            self._cooldown_until = None
            return 0.0
        return remaining

    def is_in_cooldown(self) -> bool:
        """Return True while an exponential cooldown timer is active."""
        return self.cooldown_remaining_s() > 0.0

    def is_blocked(self) -> bool:
        """Return True when either in active cooldown or hard locked out."""
        return self.is_locked_out or self.is_in_cooldown()

    def record_failure(self) -> bool:
        """Record a verification failure; trigger cooldown or hard lockout when thresholds hit."""
        if self._hard_locked_out:
            return True
        if self.is_in_cooldown():
            return True

        self._consecutive_failures += 1
        if self._consecutive_failures < self._config.max_failed_verifications:
            return False

        tiers = self._config.lockout_cooldown_seconds
        if self._cooldown_tier < len(tiers):
            duration = float(tiers[self._cooldown_tier])
            self._cooldown_until = self._clock() + duration
            self._cooldown_tier += 1
            return True

        self._hard_locked_out = True
        return True

    def record_success(self) -> None:
        """Reset failure count and cooldown tiers after a verified utterance (if not hard-locked)."""
        if not self._hard_locked_out and not self.is_in_cooldown():
            self._consecutive_failures = 0
            self._cooldown_tier = 0
            self._cooldown_until = None

    def has_password(self) -> bool:
        """Return True if a lockout recovery password is stored in the OS keyring."""
        return (
            self._keyring.get_password(
                self._config.keyring_service,
                self._config.lockout_password_username,
            )
            is not None
        )

    def set_password(self, password: str) -> None:
        """Store salted scrypt hash of the lockout recovery password in OS keyring."""
        self._keyring.set_password(
            self._config.keyring_service,
            self._config.lockout_password_username,
            hash_secret(password),
        )

    def unlock_with_password(self, password: str) -> bool:
        """Verify keyboard password and clear lockout and cooldown state if valid."""
        stored = self._keyring.get_password(
            self._config.keyring_service,
            self._config.lockout_password_username,
        )
        if not stored:
            return False
        if verify_secret(password, stored):
            self._consecutive_failures = 0
            self._cooldown_tier = 0
            self._cooldown_until = None
            self._hard_locked_out = False
            return True
        return False

    def has_pin(self) -> bool:
        """Return True if a high-risk PIN/challenge phrase is stored in the OS keyring."""
        return (
            self._keyring.get_password(
                self._config.keyring_service,
                self._config.pin_username,
            )
            is not None
        )

    def set_pin(self, pin: str) -> None:
        """Store salted scrypt hash of the high-risk PIN/challenge phrase in OS keyring."""
        self._keyring.set_password(
            self._config.keyring_service,
            self._config.pin_username,
            hash_secret(pin),
        )

    def verify_pin(self, pin: str) -> bool:
        """Verify keyboard PIN/challenge phrase against the OS keyring hash."""
        stored = self._keyring.get_password(
            self._config.keyring_service,
            self._config.pin_username,
        )
        if not stored:
            return False
        return verify_secret(pin, stored)
