"""Tests for Silero VAD speech start/end state machine."""

from __future__ import annotations

from collections import deque

import numpy as np

from core.config import AudioConfig, VadConfig
from core.vad import SileroVAD


class _FakeChunkSource:
    def __init__(self, chunks: list[np.ndarray]) -> None:
        self._chunks = deque(chunks)

    def read_chunk(self, timeout: float = 0.5) -> np.ndarray | None:
        return self._chunks.popleft() if self._chunks else None


class _FakeScorer:
    def __init__(self, probs: list[float]) -> None:
        self._probs = deque(probs)
        self.reset_count = 0

    def __call__(self, chunk: np.ndarray, sample_rate: int) -> float:
        return self._probs.popleft() if self._probs else 0.0

    def reset_states(self) -> None:
        self.reset_count += 1


def _configs() -> tuple[AudioConfig, VadConfig]:
    audio_cfg = AudioConfig(
        sample_rate=16000,
        channels=1,
        dtype="float32",
        block_size=512,
        input_device=None,
        output_device=None,
        max_record_seconds=2.0,
    )
    vad_cfg = VadConfig(
        threshold=0.5,
        min_speech_ms=64,       # 2 frames (32 ms each)
        min_silence_ms=64,      # 2 frames of trailing silence
        speech_pad_ms=32,       # 1 frame pre-roll
        no_speech_timeout_s=0.16,  # 5 frames
    )
    return audio_cfg, vad_cfg


def test_vad_detects_speech_start_and_end_with_preroll() -> None:
    audio_cfg, vad_cfg = _configs()
    # Frame values identify which frames were retained: 0,1 = silence, 2..4 = speech, 5..6 = silence
    chunks = [np.full(512, float(i), dtype=np.float32) for i in range(7)]
    probs = [0.1, 0.1, 0.9, 0.9, 0.9, 0.1, 0.1]

    scorer = _FakeScorer(probs)
    vad = SileroVAD(audio_cfg, vad_cfg, scorer=scorer)
    utterance = vad.record_utterance(_FakeChunkSource(chunks))

    assert utterance is not None
    # Expect 1 pre-roll frame (1.0) + 3 speech frames (2.0, 3.0, 4.0) + 2 silence frames (5.0, 6.0)
    assert utterance.shape == (6 * 512,)
    assert utterance[0] == 1.0
    assert utterance[-1] == 6.0
    assert scorer.reset_count == 2


def test_vad_returns_none_on_no_speech_timeout() -> None:
    audio_cfg, vad_cfg = _configs()
    chunks = [np.zeros(512, dtype=np.float32) for _ in range(10)]
    probs = [0.05] * 10

    vad = SileroVAD(audio_cfg, vad_cfg, scorer=_FakeScorer(probs))
    utterance = vad.record_utterance(_FakeChunkSource(chunks))

    assert utterance is None


def test_vad_boosts_quiet_speech_copy_for_scoring_without_mutating_chunk() -> None:
    audio_cfg, base_vad_cfg = _configs()
    vad_cfg = VadConfig(
        threshold=base_vad_cfg.threshold,
        min_speech_ms=64,
        min_silence_ms=64,
        speech_pad_ms=0,
        no_speech_timeout_s=0.16,
        min_speech_peak=0.004,
    )
    seen_peaks: list[float] = []

    class _PeakInspectScorer:
        def __call__(self, chunk: np.ndarray, _sr: int) -> float:
            peak = float(np.max(np.abs(chunk)))
            seen_peaks.append(peak)
            return 0.85 if len(seen_peaks) <= 2 else 0.1

        def reset_states(self) -> None:
            pass

    quiet_chunks = [np.full(512, 0.02, dtype=np.float32) for _ in range(4)]
    vad = SileroVAD(audio_cfg, vad_cfg, scorer=_PeakInspectScorer())
    utterance = vad.record_utterance(_FakeChunkSource(quiet_chunks))

    assert utterance is not None
    # Scoring received a boosted level (~0.10) while captured utterance kept raw samples (0.02).
    assert seen_peaks[0] >= 0.09
    assert np.allclose(utterance[:512], 0.02, atol=1e-5)


def test_vad_aborts_immediately_when_should_abort_is_true() -> None:
    audio_cfg, vad_cfg = _configs()
    chunks = [np.ones(512, dtype=np.float32) for _ in range(5)]
    vad = SileroVAD(audio_cfg, vad_cfg, scorer=_FakeScorer([0.9] * 5))

    utterance = vad.record_utterance(_FakeChunkSource(chunks), should_abort=lambda: True)

    assert utterance is None


def test_vad_trims_excess_trailing_silence_frames() -> None:
    audio_cfg, base_vad_cfg = _configs()
    vad_cfg = VadConfig(
        threshold=base_vad_cfg.threshold,
        min_speech_ms=64,
        min_silence_ms=160,  # 5 frames
        speech_pad_ms=0,
        no_speech_timeout_s=0.32,
    )
    # 2 speech frames + 5 trailing silence frames -> expect 2 speech + 2 trailing pad = 4 frames
    chunks = [np.full(512, float(i + 1), dtype=np.float32) for i in range(7)]
    probs = [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1]

    vad = SileroVAD(audio_cfg, vad_cfg, scorer=_FakeScorer(probs))
    utterance = vad.record_utterance(_FakeChunkSource(chunks))

    assert utterance is not None
    assert utterance.shape == (4 * 512,)
    assert utterance[-1] == 4.0


def test_vad_ignores_quiet_ambient_clicks_below_min_speech_peak() -> None:
    audio_cfg, base_vad_cfg = _configs()
    vad_cfg = VadConfig(
        threshold=base_vad_cfg.threshold,
        min_speech_ms=64,
        min_silence_ms=64,
        speech_pad_ms=0,
        no_speech_timeout_s=0.16,
        min_speech_peak=0.015,
    )
    chunks = [np.full(512, 0.004, dtype=np.float32) for _ in range(5)]
    probs = [0.8, 0.8, 0.8, 0.1, 0.1]

    vad = SileroVAD(audio_cfg, vad_cfg, scorer=_FakeScorer(probs))
    utterance = vad.record_utterance(_FakeChunkSource(chunks))

    assert utterance is None


def test_vad_boosts_quiet_speech_copy_for_scoring_without_mutating_chunk() -> None:
    audio_cfg, base_vad_cfg = _configs()
    vad_cfg = VadConfig(
        threshold=base_vad_cfg.threshold,
        min_speech_ms=64,
        min_silence_ms=64,
        speech_pad_ms=0,
        no_speech_timeout_s=0.16,
        min_speech_peak=0.004,
    )
    seen_peaks: list[float] = []

    class _PeakInspectScorer:
        def __call__(self, chunk: np.ndarray, _sr: int) -> float:
            peak = float(np.max(np.abs(chunk)))
            seen_peaks.append(peak)
            return 0.85 if len(seen_peaks) <= 2 else 0.1

        def reset_states(self) -> None:
            pass

    quiet_chunks = [np.full(512, 0.02, dtype=np.float32) for _ in range(4)]
    vad = SileroVAD(audio_cfg, vad_cfg, scorer=_PeakInspectScorer())
    utterance = vad.record_utterance(_FakeChunkSource(quiet_chunks))

    assert utterance is not None
    # Scoring received a boosted level (~0.10) while captured utterance kept raw samples (0.02).
    assert seen_peaks[0] >= 0.09
    assert np.allclose(utterance[:512], 0.02, atol=1e-5)
