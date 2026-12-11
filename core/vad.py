"""Silero VAD speech start/end detector operating on in-memory audio frames."""

from __future__ import annotations

from collections import deque
import math
from typing import Callable, Protocol

import numpy as np

from core.audio import clear_audio_buffer
from core.config import AudioConfig, VadConfig


class ChunkSource(Protocol):
    """Stream source providing fixed-size audio chunks."""

    def read_chunk(self, timeout: float = 0.5) -> np.ndarray | None:
        """Read the next float32 mono chunk, or None on timeout."""


class VadScorer(Protocol):
    """Probability scorer for single audio chunks."""

    def __call__(self, chunk: np.ndarray, sample_rate: int) -> float:
        """Return speech probability in [0.0, 1.0]."""

    def reset_states(self) -> None:
        """Reset internal RNN/stateful buffers between utterances."""


class _SileroModelAdapter:
    """Lazy wrapper around the offline silero-vad PyTorch model."""

    def __init__(self) -> None:
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()

    def __call__(self, chunk: np.ndarray, sample_rate: int) -> float:
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(chunk)
            return float(self._model(tensor, sample_rate).item())

    def reset_states(self) -> None:
        self._model.reset_states()


class SileroVAD:
    """Detect speech onset and trailing silence to capture one spoken utterance."""

    def __init__(
        self,
        audio_config: AudioConfig,
        vad_config: VadConfig,
        scorer: VadScorer | None = None,
    ) -> None:
        self._audio = audio_config
        self._vad = vad_config
        self._scorer: VadScorer = scorer if scorer is not None else _SileroModelAdapter()

        frame_ms = (audio_config.block_size / audio_config.sample_rate) * 1000.0
        self._frame_ms = frame_ms
        self._pad_frames = max(0, round(vad_config.speech_pad_ms / frame_ms))
        self._min_speech_frames = max(1, math.ceil(vad_config.min_speech_ms / frame_ms))
        self._min_silence_frames = max(1, math.ceil(vad_config.min_silence_ms / frame_ms))
        self._trailing_pad_frames = min(2, self._min_silence_frames)
        self._no_speech_frames = max(
            1, math.ceil((vad_config.no_speech_timeout_s * 1000.0) / frame_ms)
        )
        self._max_total_frames = max(
            1, math.ceil((audio_config.max_record_seconds * 1000.0) / frame_ms)
        )

    def _score_chunk(self, chunk: np.ndarray) -> float:
        """Score a chunk with Silero VAD, gently boosting distant speech above noise floor."""
        peak = float(np.max(np.abs(chunk)))
        floor = max(0.002, self._vad.min_speech_peak)
        if peak >= floor and peak < 0.20:
            gain = min(8.0, 0.30 / peak)
            boosted = np.clip(chunk * gain, -1.0, 1.0).astype(np.float32, copy=False)
            try:
                return self._scorer(boosted, self._audio.sample_rate)
            finally:
                clear_audio_buffer(boosted)
        return self._scorer(chunk, self._audio.sample_rate)
    def record_utterance(
        self,
        source: ChunkSource,
        should_abort: Callable[[], bool] | None = None,
        no_speech_timeout_s: float | None = None,
        initial_audio: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Wait for speech start and capture until trailing silence, max duration, or abort."""
        self._scorer.reset_states()
        no_speech_frames = (
            max(1, math.ceil((no_speech_timeout_s * 1000.0) / self._frame_ms))
            if no_speech_timeout_s is not None
            else self._no_speech_frames
        )
        initial_chunks: list[np.ndarray] = []
        if initial_audio is not None and initial_audio.size > 0:
            step = self._audio.block_size
            for start in range(0, initial_audio.size, step):
                initial_chunks.append(
                    np.array(initial_audio[start : start + step], dtype=np.float32, copy=True)
                )
        pre_roll: deque[np.ndarray] = deque(
            initial_chunks,
            maxlen=max(self._pad_frames, len(initial_chunks)),
        )
        candidate_speech: list[np.ndarray] = []
        recorded: list[np.ndarray] = []

        in_speech = False
        consecutive_speech = 0
        consecutive_silence = 0
        waited_frames = 0

        try:
            while len(recorded) < self._max_total_frames:
                if should_abort is not None and should_abort():
                    return None
                chunk = source.read_chunk(timeout=0.1)
                if chunk is None:
                    waited_frames += 1
                    if not in_speech and waited_frames >= no_speech_frames:
                        return None
                    continue

                prob = self._score_chunk(chunk)
                is_speech = prob >= self._vad.threshold

                if not in_speech:
                    waited_frames += 1
                    if is_speech:
                        consecutive_speech += 1
                        candidate_speech.append(chunk)
                        if consecutive_speech >= self._min_speech_frames:
                            in_speech = True
                            recorded.extend(pre_roll)
                            recorded.extend(candidate_speech)
                            pre_roll.clear()
                            candidate_speech.clear()
                            consecutive_silence = 0
                    else:
                        consecutive_speech = 0
                        for stale in candidate_speech:
                            pre_roll.append(stale)
                        candidate_speech.clear()
                        pre_roll.append(chunk)

                    if not in_speech and waited_frames >= no_speech_frames:
                        return None
                else:
                    recorded.append(chunk)
                    if is_speech:
                        consecutive_silence = 0
                    else:
                        consecutive_silence += 1
                        if consecutive_silence >= self._min_silence_frames:
                            # Trim excess trailing silence while keeping a small tail pad.
                            trim_count = consecutive_silence - self._trailing_pad_frames
                            if trim_count > 0:
                                for stale in recorded[-trim_count:]:
                                    clear_audio_buffer(stale)
                                del recorded[-trim_count:]
                            break

            if not recorded:
                return None
            utterance = np.concatenate(recorded).astype(np.float32, copy=False)
            if (
                self._vad.min_speech_peak > 0.0
                and float(np.max(np.abs(utterance))) < self._vad.min_speech_peak
            ):
                clear_audio_buffer(utterance)
                return None
            return utterance
        finally:
            self._scorer.reset_states()
            for buf in pre_roll:
                clear_audio_buffer(buf)
            for buf in candidate_speech:
                clear_audio_buffer(buf)
            for buf in recorded:
                clear_audio_buffer(buf)
            pre_roll.clear()
            candidate_speech.clear()
            recorded.clear()
