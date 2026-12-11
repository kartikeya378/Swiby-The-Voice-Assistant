"""Tests for scrypt secret hashing, exponential cooldowns, and keyboard unlock."""

from __future__ import annotations

from core.config import SecurityConfig
from security.lockout import LockoutManager, hash_secret, verify_secret
from tests.test_speaker_id import _MemoryKeyring


def _sec_cfg(
    max_failures: int = 4,
    cooldowns: tuple[int, ...] = (30, 120, 600),
) -> SecurityConfig:
    return SecurityConfig(
        delete_audio_after_stt=True,
        speaker_verification_enabled=True,
        speaker_threshold=0.25,
        speaker_high_threshold=0.45,
        max_failed_verifications=max_failures,
        lockout_cooldown_seconds=cooldowns,
    )


def test_scrypt_hash_and_verify_secret() -> None:
    stored1 = hash_secret("my-secret-pass")
    stored2 = hash_secret("my-secret-pass")
    assert stored1.startswith("scrypt$")
    assert stored1 != stored2  # Distinct random salts
    assert "my-secret-pass" not in stored1
    assert verify_secret("my-secret-pass", stored1) is True
    assert verify_secret("wrong-pass", stored1) is False


def test_exponential_cooldown_30s_120s_600s_then_keyboard_lockout() -> None:
    now = [100.0]
    kr = _MemoryKeyring()
    lm = LockoutManager(
        _sec_cfg(max_failures=4, cooldowns=(30, 120, 600)),
        keyring_backend=kr,
        clock=lambda: now[0],
    )
    lm.set_password("unlock123")
    lm.set_pin("9944")

    assert lm.has_password() is True
    assert lm.has_pin() is True
    assert lm.verify_pin("9944") is True
    assert lm.verify_pin("0000") is False

    # Failures 1..3 allow retry; success resets counter
    for _ in range(3):
        assert lm.record_failure() is False
    lm.record_success()
    assert lm.consecutive_failures == 0

    # Failures 1..3 -> normal; 4th failure triggers 30s cooldown
    for _ in range(3):
        assert lm.record_failure() is False
    assert lm.record_failure() is True
    assert lm.is_in_cooldown() is True
    assert lm.is_locked_out is False
    assert lm.cooldown_remaining_s() == 30.0

    # After 30s passes -> next failure escalates to 2 min (120s)
    now[0] += 30.1
    assert lm.is_in_cooldown() is False
    assert lm.record_failure() is True
    assert lm.cooldown_remaining_s() == 120.0

    # After 120s passes -> next failure escalates to 10 min (600s)
    now[0] += 120.1
    assert lm.record_failure() is True
    assert lm.cooldown_remaining_s() == 600.0

    # After 600s passes -> next failure triggers hard keyboard-password lockout
    now[0] += 600.1
    assert lm.record_failure() is True
    assert lm.is_locked_out is True

    # Wrong password keeps hard lockout active; correct password clears everything
    assert lm.unlock_with_password("bad") is False
    assert lm.is_locked_out is True
    assert lm.unlock_with_password("unlock123") is True
    assert lm.is_locked_out is False
    assert lm.consecutive_failures == 0
    assert lm.cooldown_tier == 0


def test_valid_speaker_after_cooldown_resets_tiers() -> None:
    now = [0.0]
    lm = LockoutManager(
        _sec_cfg(max_failures=4, cooldowns=(30, 120, 600)),
        keyring_backend=_MemoryKeyring(),
        clock=lambda: now[0],
    )
    for _ in range(4):
        lm.record_failure()
    assert lm.cooldown_tier == 1
    now[0] += 31.0
    lm.record_success()
    assert lm.consecutive_failures == 0
    assert lm.cooldown_tier == 0
