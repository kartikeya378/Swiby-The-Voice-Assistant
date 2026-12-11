"""Benchmark faster-whisper models (base vs small) side by side on saved WAV clips."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Callable, Sequence
import wave

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.audio import clear_audio_buffer, resample_linear
from core.config import AppConfig, SttConfig, load_config
from core.stt import TranscriptionResult, WhisperSTT

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_DEBUG_DIR = PROJECT_ROOT / "debug"


@dataclass(frozen=True)
class ClipBenchmarkEntry:
    """Single model's transcription output and timing for one clip."""

    model_size: str
    elapsed_s: float
    result: TranscriptionResult


@dataclass(frozen=True)
class ClipComparison:
    """Side-by-side comparison across models for one WAV file."""

    clip_path: Path
    audio_duration_s: float
    entries: dict[str, ClipBenchmarkEntry]


def load_wav_mono_16k(path: Path, target_sample_rate: int = 16000) -> np.ndarray:
    """Load a mono/stereo PCM WAV file as 16 kHz float32 audio in [-1.0, 1.0]."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"WAV file not found: {resolved}")

    with wave.open(str(resolved), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1).astype(np.float32, copy=False)
    if sample_rate != target_sample_rate:
        data = resample_linear(data, sample_rate, target_sample_rate)
    return np.ascontiguousarray(data, dtype=np.float32)


def benchmark_models(
    clip_paths: Sequence[Path],
    base_stt_config: SttConfig,
    *,
    models: Sequence[str] = ("base", "small"),
    sample_rate: int = 16000,
    stt_factory: Callable[[SttConfig], WhisperSTT] = WhisperSTT,
) -> list[ClipComparison]:
    """Run every model over the same saved WAV clips and record transcripts + timings."""
    resolved_clips = [Path(p) for p in clip_paths]
    if not resolved_clips:
        raise ValueError("No WAV clips found to benchmark.")

    loaded_audio: list[tuple[Path, np.ndarray]] = []
    runners: dict[str, WhisperSTT] = {
        model_name: stt_factory(replace(base_stt_config, model_size=model_name))
        for model_name in models
    }

    try:
        for path in resolved_clips:
            loaded_audio.append((path, load_wav_mono_16k(path, target_sample_rate=sample_rate)))

        comparisons: list[ClipComparison] = []
        for path, audio in loaded_audio:
            duration_s = float(audio.size) / float(sample_rate) if sample_rate > 0 else 0.0
            per_model: dict[str, ClipBenchmarkEntry] = {}
            for model_name in models:
                t0 = time.perf_counter()
                result = runners[model_name].transcribe_with_info(audio)
                elapsed = time.perf_counter() - t0
                per_model[model_name] = ClipBenchmarkEntry(
                    model_size=model_name,
                    elapsed_s=elapsed,
                    result=result,
                )
            comparisons.append(
                ClipComparison(
                    clip_path=path,
                    audio_duration_s=duration_s,
                    entries=per_model,
                )
            )
        return comparisons
    finally:
        for _, audio in loaded_audio:
            clear_audio_buffer(audio)


def format_benchmark_report(
    comparisons: Sequence[ClipComparison],
    models: Sequence[str] = ("base", "small"),
) -> str:
    """Format side-by-side transcripts, timing, and Whisper confidence stats."""
    lines: list[str] = []
    totals: dict[str, float] = {m: 0.0 for m in models}
    for comp in comparisons:
        lines.append(f"=== {comp.clip_path.name} ({comp.audio_duration_s:.2f}s) ===")
        for model_name in models:
            entry = comp.entries[model_name]
            totals[model_name] += entry.elapsed_s
            res = entry.result
            lp = f"{res.avg_logprob:.3f}" if res.avg_logprob is not None else "n/a"
            ns = f"{res.no_speech_prob:.3f}" if res.no_speech_prob is not None else "n/a"
            lines.append(
                f"  [{model_name:5s}] ({entry.elapsed_s:.3f}s | avg_lp={lp} | no_speech={ns}): "
                f"{res.text!r}"
            )
    count = max(1, len(comparisons))
    summary = " | ".join(
        f"{m}: total={totals[m]:.3f}s avg={totals[m] / count:.3f}s/clip" for m in models
    )
    lines.append(f"[Summary] clips={len(comparisons)} | {summary}")
    return "\n".join(lines)


def resolve_clip_paths(clips_arg: Sequence[Path] | None, debug_dir: Path = DEFAULT_DEBUG_DIR) -> list[Path]:
    """Collect WAV files from explicit paths or default debug/ directory."""
    if not clips_arg:
        if not debug_dir.is_dir():
            return []
        return sorted(p for p in debug_dir.glob("*.wav") if p.is_file())

    found: list[Path] = []
    for item in clips_arg:
        p = Path(item)
        if p.is_dir():
            found.extend(sorted(wav for wav in p.glob("*.wav") if wav.is_file()))
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"Clip path not found: {p}")
    return found


def run_benchmark(
    config_path: Path,
    *,
    clips: Sequence[Path] | None = None,
    models: Sequence[str] = ("base", "small"),
) -> list[ClipComparison]:
    """Load config, resolve clips, benchmark models side by side, and print report."""
    cfg: AppConfig = load_config(config_path)
    clip_paths = resolve_clip_paths(clips)
    if not clip_paths:
        raise FileNotFoundError(
            "No WAV clips found. Run 'scripts/audio_check.py --keep' or pass --clips <wav...>."
        )
    comparisons = benchmark_models(
        clip_paths,
        cfg.stt,
        models=models,
        sample_rate=cfg.audio.sample_rate,
    )
    print(format_benchmark_report(comparisons, models=models))
    return comparisons


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark faster-whisper base vs small on WAV clips.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--clips",
        type=Path,
        nargs="*",
        default=None,
        help="WAV files or folder (defaults to debug/*.wav)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["base", "small"],
        help="Whisper model sizes to compare (default: base small)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_benchmark(args.config, clips=args.clips, models=args.models)
