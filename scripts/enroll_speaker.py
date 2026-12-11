"""Enroll the owner's voiceprint (20 varied phrases) and scrypt secrets in OS keyring."""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.audio import AudioCapture, clear_audio_buffer
from core.config import SecurityConfig, load_config
from core.vad import SileroVAD
from security.lockout import LockoutManager
from security.speaker_id import SpeakerVerifier, compute_embedding_spread

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

# 20 varied enrollment prompts: short commands, medium requests, and free speech.
ENROLLMENT_PHRASES: tuple[str, ...] = (
    # Short commands
    "Swiby, stop.",
    "Swee-bee, mute.",
    "Swiby, what time is it?",
    "Swee-bee, lock screen.",
    "Swiby, open notepad.",
    # Medium commands & queries
    "Swiby, what is the weather like today?",
    "Swee-bee, set a timer for fifteen minutes.",
    "Swiby, turn the volume up by twenty percent.",
    "Swee-bee, add buy espresso beans to my todo list.",
    "Swiby, search my notes for speaker verification.",
    "Check my battery percentage and CPU status.",
    "Take a note: review the security audit logs tonight.",
    "Swiby, open YouTube and lower screen brightness.",
    "Take a screenshot and find file report.",
    # Conversational / phonetically rich sentences
    "The quick brown fox jumps calmly over the lazy brown dog.",
    "Remember that my offline assistant runs locally on Windows eleven.",
    "Always verify speaker identity before running sensitive actions.",
    # Free speech prompts
    "Free speech: describe in one sentence what you plan to work on today.",
    "Free speech: name three things near your desk right now.",
    "Free speech: tell Swiby what music or hobby you enjoy most.",
)


def assess_clip_quality(
    audio: np.ndarray, sample_rate: int, config: SecurityConfig
) -> tuple[bool, str]:
    """Validate duration, signal floor (not too quiet), and headroom (not clipped)."""
    if audio.size == 0:
        return False, "no audio captured"

    duration_s = audio.size / float(sample_rate)
    if duration_s < config.min_enroll_seconds:
        return (
            False,
            f"too short ({duration_s:.2f}s < {config.min_enroll_seconds:.2f}s)",
        )

    abs_audio = np.abs(audio)
    peak = float(np.max(abs_audio))
    rms = float(np.sqrt(np.mean(np.square(audio))))

    if peak < config.min_enroll_peak or rms < config.min_enroll_peak * 0.15:
        return (
            False,
            f"too quiet (peak={peak:.4f} < {config.min_enroll_peak:.4f}); speak closer or louder",
        )

    clipped_fraction = float(np.mean(abs_audio >= config.max_enroll_clip_peak))
    if peak >= 0.999 or clipped_fraction > 0.005:
        return (
            False,
            f"audio clipped (peak={peak:.4f}); move slightly away from the microphone",
        )

    return True, "ok"


def configure_security_secrets(security_cfg: SecurityConfig, force: bool = False) -> None:
    """Prompt for lockout recovery password and high-risk PIN and store scrypt hashes in keyring."""
    lockout = LockoutManager(security_cfg)
    if force or not lockout.has_password():
        while True:
            pw1 = getpass.getpass("\n[Security] Set lockout recovery password (stored as scrypt hash in keyring): ")
            if not pw1.strip():
                print("  Password cannot be empty.")
                continue
            pw2 = getpass.getpass("[Security] Confirm lockout recovery password: ")
            if pw1 != pw2:
                print("  Passwords did not match. Try again.")
                continue
            lockout.set_password(pw1)
            print("[Security] Lockout password hash stored in OS keyring.")
            break

    if force or not lockout.has_pin():
        while True:
            pin1 = getpass.getpass("[Security] Set high-risk keyboard PIN/challenge phrase: ")
            if not pin1.strip():
                print("  PIN cannot be empty.")
                continue
            pin2 = getpass.getpass("[Security] Confirm high-risk PIN/challenge phrase: ")
            if pin1 != pin2:
                print("  PINs did not match. Try again.")
                continue
            lockout.set_pin(pin1)
            print("[Security] High-risk PIN hash stored in OS keyring.")
            break


def enroll_from_mic(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Record 20 varied phrases, filter poor clips, compute centroid+spread, and store encrypted."""
    cfg = load_config(config_path)
    total = cfg.security.enrollment_phrases_count

    print("[Enroll] Loading Silero VAD and SpeechBrain ECAPA-TDNN...")
    vad = SileroVAD(cfg.audio, cfg.vad)
    verifier = SpeakerVerifier(cfg.security)
    verifier.warmup()

    embeddings: list[np.ndarray] = []
    idx = 0
    while len(embeddings) < total:
        phrase = ENROLLMENT_PHRASES[idx % len(ENROLLMENT_PHRASES)]
        print(f"\n[Enroll] Phrase {len(embeddings) + 1}/{total}:")
        print(f'  Prompt: "{phrase}"')
        input("  Press Enter, then speak naturally...")

        audio: np.ndarray | None = None
        try:
            with AudioCapture(cfg.audio) as capture:
                audio = vad.record_utterance(capture)

            if audio is None or audio.size == 0:
                print("  Rejected: no speech detected. Let's try again.")
                continue

            ok, reason = assess_clip_quality(audio, cfg.audio.sample_rate, cfg.security)
            if not ok:
                print(f"  Rejected: {reason}. Please re-record this phrase.")
                continue

            duration_s = audio.size / cfg.audio.sample_rate
            peak = float(np.max(np.abs(audio)))
            emb = verifier.embed(audio)
            embeddings.append(emb)
            idx += 1
            print(f"  Accepted ({duration_s:.2f}s, peak={peak:.3f}).")
        finally:
            clear_audio_buffer(audio)
            audio = None

    voiceprint = verifier.enroll_embeddings(embeddings)
    spread_mean, spread_std = compute_embedding_spread(embeddings, voiceprint)
    print("\n[Enroll] Encrypted voiceprint + spread stored in OS keyring.")
    print(
        f"[Enroll] Intra-speaker spread across {len(embeddings)} phrases: "
        f"mean={spread_mean:.4f}, std={spread_std:.4f}"
    )
    configure_security_secrets(cfg.security, force=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enroll owner voiceprint (20 varied phrases) and scrypt secrets for Swiby"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--set-secrets",
        action="store_true",
        help="Only configure/update lockout password and high-risk PIN in OS keyring",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.set_secrets:
        configure_security_secrets(load_config(args.config).security, force=True)
    else:
        enroll_from_mic(args.config)
