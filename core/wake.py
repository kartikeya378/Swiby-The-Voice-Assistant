"""Swappable wake-word detection: VAD+STT (Swiby/Swee-bee/Dooby) or openWakeWord."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import Callable, Protocol

import numpy as np

from core.audio import (
    clear_audio_buffer,
    normalize_audio,
    remove_low_freq_rumble,
    save_wav_pcm16,
)
from core.config import AudioConfig, DebugConfig, WakeConfig
from core.stt import TranscriptionResult, WhisperSTT
from core.vad import SileroVAD
from nlu.corrector import VocabularyCorrector
from nlu.router import IntentRouter
from security.audit import AuditLogger
from security.lockout import LockoutManager
from security.speaker_id import SpeakerVerifier, VerificationResult

logger = logging.getLogger(__name__)


class WakeChunkSource(Protocol):
    """Stream source providing 16 kHz float32 audio chunks."""

    def read_chunk(self, timeout: float = 0.5) -> np.ndarray | None:
        """Read the next audio chunk, or None on timeout."""


class WakeModelBackend(Protocol):
    """Protocol for swappable wake-word backends (openWakeWord or test doubles)."""

    def predict(self, pcm16: np.ndarray) -> dict[str, float]:
        """Score a 16 kHz int16 mono chunk and return {model_name: confidence}."""

    def reset(self) -> None:
        """Reset any internal rolling prediction state."""


@dataclass(frozen=True)
class WakeDetection:
    """Represents a streaming wake-word model detection event."""

    model_name: str
    score: float


@dataclass(frozen=True)
class WakeOutcome:
    """Result from VAD+STT wake listening (or hotkey fallback)."""

    trigger: str
    result: TranscriptionResult | None = None
    remainder: str = ""
    duration_s: float | None = None
    peak_amp: float | None = None
    speaker_score: float | None = None
    verification: VerificationResult | None = None


def _resolve_model_target(model_path: str, project_root: Path | None = None) -> tuple[str, bool]:
    """Return (resolved_target, is_custom_file) for a model name or file path."""
    looks_like_path = any(sep in model_path for sep in ("/", "\\")) or model_path.endswith(
        (".onnx", ".tflite")
    )
    if not looks_like_path:
        return model_path, False

    candidate = Path(model_path)
    if not candidate.is_absolute() and project_root is not None:
        candidate = (project_root / candidate).resolve()
    return str(candidate), True


class _OpenWakeWordBackend:
    """Lazy wrapper around openwakeword.model.Model."""

    def __init__(self, config: WakeConfig, project_root: Path | None = None) -> None:
        target, is_custom_file = _resolve_model_target(config.model_path, project_root)
        if is_custom_file and not Path(target).is_file():
            raise FileNotFoundError(f"Custom wake-word model not found: {target}")

        from openwakeword.model import Model
        from openwakeword.utils import download_models

        try:
            self._model = Model(
                wakeword_models=[target],
                inference_framework=config.inference_framework,
            )
        except Exception:
            if is_custom_file:
                raise
            logger.info("Downloading built-in openWakeWord model '%s'...", target)
            download_models([target])
            self._model = Model(
                wakeword_models=[target],
                inference_framework=config.inference_framework,
            )

    def predict(self, pcm16: np.ndarray) -> dict[str, float]:
        scores = self._model.predict(pcm16)
        return {str(name): float(score) for name, score in scores.items()}

    def reset(self) -> None:
        self._model.reset()


class WakeDetector:
    """Streaming openWakeWord detector for custom .onnx models (with hotkey fallback)."""

    def __init__(
        self,
        wake_config: WakeConfig,
        audio_config: AudioConfig,
        backend: WakeModelBackend | None = None,
        project_root: Path | None = None,
    ) -> None:
        if audio_config.sample_rate != 16000:
            raise ValueError("openWakeWord requires a 16000 Hz sample_rate.")
        self._config = wake_config
        self._backend: WakeModelBackend = (
            backend
            if backend is not None
            else _OpenWakeWordBackend(wake_config, project_root=project_root)
        )
        self._last_trigger_at: float = float("-inf")
        chunk_seconds = audio_config.block_size / float(audio_config.sample_rate)
        self._pre_roll_max_chunks = (
            max(0, math.ceil(wake_config.pre_roll_seconds / chunk_seconds))
            if wake_config.pre_roll_seconds > 0.0 and chunk_seconds > 0.0
            else 0
        )
        self._pre_roll: deque[np.ndarray] = deque()

    @property
    def threshold(self) -> float:
        """Confidence threshold in [0.0, 1.0] (falls back to 1 - sensitivity if unset)."""
        if self._config.threshold is not None:
            return max(0.0, min(1.0, float(self._config.threshold)))
        return max(0.0, min(1.0, 1.0 - self._config.sensitivity))

    def _append_pre_roll(self, chunk: np.ndarray) -> None:
        if self._pre_roll_max_chunks <= 0:
            return
        while len(self._pre_roll) >= self._pre_roll_max_chunks:
            evicted = self._pre_roll.popleft()
            clear_audio_buffer(evicted)
        self._pre_roll.append(np.array(chunk, dtype=np.float32, copy=True))

    def _clear_pre_roll(self) -> None:
        while self._pre_roll:
            clear_audio_buffer(self._pre_roll.popleft())

    def consume_pre_roll(self) -> np.ndarray | None:
        """Return concatenated pre-roll audio and wipe internal pre-roll buffers."""
        if not self._pre_roll:
            return None
        combined = np.concatenate(list(self._pre_roll)).astype(np.float32, copy=False)
        self._clear_pre_roll()
        return combined

    def reset(self) -> None:
        """Reset backend prediction buffers and clear pre-roll audio."""
        self._clear_pre_roll()
        self._backend.reset()

    def process_chunk_with_scores(
        self,
        chunk: np.ndarray,
        now: float | None = None,
    ) -> tuple[dict[str, float], WakeDetection | None]:
        """Score one float32 chunk and return (all_scores, WakeDetection | None)."""
        if chunk.size == 0:
            return {}, None

        self._append_pre_roll(chunk)
        pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
        try:
            scores = self._backend.predict(pcm16)
        finally:
            clear_audio_buffer(pcm16)

        if not scores:
            return {}, None

        best_model, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score < self.threshold:
            return scores, None

        current_time = time.monotonic() if now is None else now
        if current_time - self._last_trigger_at < self._config.cooldown_seconds:
            return scores, None

        self._last_trigger_at = current_time
        self._backend.reset()
        return scores, WakeDetection(model_name=best_model, score=best_score)

    def process_chunk(
        self,
        chunk: np.ndarray,
        now: float | None = None,
    ) -> WakeDetection | None:
        """Score one float32 chunk and return WakeDetection if threshold & cooldown pass."""
        _, detection = self.process_chunk_with_scores(chunk, now=now)
        return detection

    def wait_for_wake_with_preroll(
        self,
        source: WakeChunkSource,
        stop_event: threading.Event,
        hotkey_event: threading.Event | None = None,
        mute_event: threading.Event | None = None,
        on_idle: Callable[[], None] | None = None,
        idle_timeout_s: float = 3.0,
    ) -> tuple[str, np.ndarray | None] | None:
        """Block until wake triggers, hotkey triggers, or stop_event sets; return (trigger, pre_roll)."""
        self.reset()
        last_idle_check = time.monotonic()
        try:
            while not stop_event.is_set():
                if mute_event is not None and mute_event.is_set():
                    self.reset()
                    if hotkey_event is not None and hotkey_event.is_set():
                        hotkey_event.clear()
                    return "muted", None

                if hotkey_event is not None and hotkey_event.is_set():
                    self._clear_pre_roll()
                    hotkey_event.clear()
                    return "hotkey", None

                chunk = source.read_chunk(timeout=0.1)
                if chunk is None:
                    if on_idle is not None and (time.monotonic() - last_idle_check) >= idle_timeout_s:
                        last_idle_check = time.monotonic()
                        on_idle()
                    continue

                try:
                    detection = self.process_chunk(chunk)
                finally:
                    clear_audio_buffer(chunk)

                if detection is not None:
                    pre_roll = self.consume_pre_roll()
                    logger.info(
                        "Wake word '%s' detected (score=%.3f, threshold=%.3f)",
                        detection.model_name,
                        detection.score,
                        self.threshold,
                    )
                    return f"wake:{detection.model_name}", pre_roll
            return None
        finally:
            self._clear_pre_roll()

    def wait_for_wake(
        self,
        source: WakeChunkSource,
        stop_event: threading.Event,
        hotkey_event: threading.Event | None = None,
        mute_event: threading.Event | None = None,
    ) -> str | None:
        """Block until wake word fires, push-to-talk hotkey fires, or stop_event is set."""
        outcome = self.wait_for_wake_with_preroll(
            source,
            stop_event,
            hotkey_event=hotkey_event,
            mute_event=mute_event,
        )
        if outcome is None:
            return None
        trigger, pre_roll = outcome
        clear_audio_buffer(pre_roll)
        return trigger


class VadSttWakeDetector:
    """Offline wake detector using Silero VAD + WhisperSTT + VocabularyCorrector."""

    def __init__(
        self,
        vad: SileroVAD,
        stt: WhisperSTT,
        corrector: VocabularyCorrector,
        audio_config: AudioConfig,
        debug_config: DebugConfig | None = None,
        router: IntentRouter | None = None,
        speaker_verifier: SpeakerVerifier | None = None,
        audit_logger: AuditLogger | None = None,
        lockout_manager: LockoutManager | None = None,
    ) -> None:
        self._vad = vad
        self._stt = stt
        self._corrector = corrector
        self._audio = audio_config
        self._debug = debug_config
        self._router = router
        self._speaker_verifier = speaker_verifier
        self._audit_logger = audit_logger
        self._lockout = lockout_manager

    def wait_for_utterance(
        self,
        source: WakeChunkSource,
        stop_event: threading.Event,
        hotkey_event: threading.Event | None = None,
        followup_deadline: float | None = None,
        return_on_idle: bool = False,
        idle_timeout_s: float | None = None,
        mute_event: threading.Event | None = None,
        on_idle: Callable[[], None] | None = None,
    ) -> WakeOutcome | None:
        """Listen for a wake-prefixed (or active follow-up) utterance or hotkey."""
        def should_abort() -> bool:
            return (
                stop_event.is_set()
                or (hotkey_event is not None and hotkey_event.is_set())
                or (mute_event is not None and mute_event.is_set())
            )

        seed_pre_roll: np.ndarray | None = (
            source.get_pre_roll(self._audio.pre_roll_seconds)
            if hasattr(source, "get_pre_roll")
            else None
        )

        while not stop_event.is_set():
            if mute_event is not None and mute_event.is_set():
                clear_audio_buffer(seed_pre_roll)
                seed_pre_roll = None
                if hotkey_event is not None and hotkey_event.is_set():
                    hotkey_event.clear()
                return WakeOutcome(trigger="muted")
            if self._lockout is not None:
                if self._lockout.is_locked_out:
                    clear_audio_buffer(seed_pre_roll)
                    return WakeOutcome(trigger="lockout")
                remaining = self._lockout.cooldown_remaining_s()
                if remaining > 0.0:
                    stop_event.wait(timeout=min(0.5, remaining))
                    continue

            if hotkey_event is not None and hotkey_event.is_set():
                clear_audio_buffer(seed_pre_roll)
                hotkey_event.clear()
                return WakeOutcome(trigger="hotkey")

            try:
                if seed_pre_roll is not None:
                    audio = self._vad.record_utterance(
                        source,
                        should_abort=should_abort,
                        no_speech_timeout_s=idle_timeout_s,
                        initial_audio=seed_pre_roll,
                    )
                else:
                    audio = self._vad.record_utterance(
                        source,
                        should_abort=should_abort,
                        no_speech_timeout_s=idle_timeout_s,
                    )
            finally:
                clear_audio_buffer(seed_pre_roll)
                seed_pre_roll = None
            if mute_event is not None and mute_event.is_set():
                clear_audio_buffer(audio)
                if hotkey_event is not None and hotkey_event.is_set():
                    hotkey_event.clear()
                return WakeOutcome(trigger="muted")
            if hotkey_event is not None and hotkey_event.is_set():
                clear_audio_buffer(audio)
                hotkey_event.clear()
                return WakeOutcome(trigger="hotkey")

            if audio is None or audio.size == 0:
                if on_idle is not None:
                    on_idle()
                if return_on_idle:
                    return WakeOutcome(trigger="idle")
                continue

            try:
                raw_peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
                audio = remove_low_freq_rumble(audio, sample_rate=self._audio.sample_rate)
                audio = normalize_audio(
                    audio,
                    target_peak=self._audio.normalize_target_peak,
                    max_gain=self._audio.normalize_max_gain,
                )
                speaker_score: float | None = None
                verification: VerificationResult | None = None
                if self._speaker_verifier is not None:
                    if raw_peak < 0.010:
                        logger.debug(
                            "Ignored quiet ambient clip before speaker verification (raw_peak=%.4f < 0.0100).",
                            raw_peak,
                        )
                        continue
                    verification = self._speaker_verifier.verify(audio)
                    speaker_score = verification.score
                    if not verification.verified:
                        reason = (
                            "denied_below_threshold"
                            if verification.enrolled
                            else "denied_not_enrolled"
                        )
                        if self._audit_logger is not None:
                            self._audit_logger.log(
                                score=verification.score,
                                intent="speaker_verify",
                                result=reason,
                            )
                        logger.info(
                            "Ignored utterance below speaker threshold (score=%.4f < %.4f)",
                            verification.score,
                            verification.threshold,
                        )
                        if (
                            self._lockout is not None
                            and verification.enrolled
                            and self._lockout.record_failure()
                        ):
                            if self._lockout.is_locked_out:
                                if self._audit_logger is not None:
                                    self._audit_logger.log(
                                        score=verification.score,
                                        intent="speaker_verify",
                                        result="lockout_triggered",
                                    )
                                return WakeOutcome(trigger="lockout")
                            remaining_s = int(round(self._lockout.cooldown_remaining_s()))
                            if self._audit_logger is not None:
                                self._audit_logger.log(
                                    score=verification.score,
                                    intent="speaker_verify",
                                    result=f"cooldown_{remaining_s}s",
                                )
                            logger.warning(
                                "Speaker verification cooldown active for %ds (tier %d).",
                                remaining_s,
                                self._lockout.cooldown_tier,
                            )
                        continue
                    if self._lockout is not None:
                        self._lockout.record_success()

                duration_s = audio.size / self._audio.sample_rate
                peak_amp = float(np.max(np.abs(audio)))
                result = self._stt.transcribe_with_info(audio)
                matched, remainder = self._corrector.extract_wake_word(result.text)
                trigger = "wake:vad_stt"
                if not matched:
                    in_followup = (
                        followup_deadline is not None and time.monotonic() <= followup_deadline
                    )
                    if in_followup and result.text.strip():
                        trigger = "wake:followup"
                        remainder = result.text.strip()
                    else:
                        exit_match = (
                            self._router.match(self._corrector.correct(result.text))
                            if self._router is not None
                            else None
                        )
                        if exit_match is None or exit_match.intent != "system_exit":
                            if result.text.strip():
                                score_info = (
                                    f"{speaker_score:.4f}"
                                    if speaker_score is not None
                                    else "n/a"
                                )
                                logger.info(
                                    "Ignored non-wake transcript (speaker_score=%s): %r",
                                    score_info,
                                    result.text,
                                )
                            continue
                        trigger = "wake:exit"
                        remainder = result.text

                if self._debug is not None and self._debug.save_last_wav:
                    save_wav_pcm16(self._debug.last_wav_path, audio, self._audio.sample_rate)
                    print(f"[Swiby] Saved debug audio to {self._debug.last_wav_path}")

                return WakeOutcome(
                    trigger=trigger,
                    result=result,
                    remainder=remainder,
                    duration_s=duration_s,
                    peak_amp=peak_amp,
                    speaker_score=speaker_score,
                    verification=verification,
                )
            finally:
                # Hard security rule #6: never retain raw audio after STT.
                clear_audio_buffer(audio)

        return None
