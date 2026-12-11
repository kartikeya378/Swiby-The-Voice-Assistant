"""Measure microphone capture metrics across 10 spoken commands and detect start clipping."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable, Sequence

import numpy as np
import sounddevice as sd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.audio import AudioCapture, clear_audio_buffer, save_wav_pcm16
from core.config import AppConfig, load_config
from core.vad import SileroVAD

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_DEBUG_DIR = PROJECT_ROOT / "debug"

CHECK_PROMPTS: tuple[str, ...] = (
    "Swiby, open Notepad.",
    "Swiby, open Chrome.",
    "Swiby, open YouTube Music and play relaxing music.",
    "Swiby, open YouTube and search for Python tutorial.",
    "Swiby, set a timer for five minutes.",
    "Swiby, increase volume.",
    "Swiby, take a screenshot.",
    "Swiby, what is the weather today?",
    "Swiby, close Notepad.",
    "Swiby, pause.",
)


@dataclass(frozen=True)
class ClipMetrics:
    """Acoustic and first-word-clipping diagnostics for one captured utterance."""

    duration_s: float
    peak: float
    rms: float
    first_100ms_rms: float
    rest_rms: float
    first_word_ratio: float
    start_clip_estimate: str


def analyze_clip(samples: np.ndarray, sample_rate: int, head_ms: float = 100.0) -> ClipMetrics:
    """Compute duration, peak, RMS, and energy in the first 100 ms vs the rest."""
    if samples.size == 0 or sample_rate <= 0:
        return ClipMetrics(
            duration_s=0.0,
            peak=0.0,
            rms=0.0,
            first_100ms_rms=0.0,
            rest_rms=0.0,
            first_word_ratio=0.0,
            start_clip_estimate="empty",
        )

    arr = np.asarray(samples, dtype=np.float64)
    duration_s = float(arr.size) / float(sample_rate)
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(np.square(arr))))

    head_samples = min(arr.size, max(1, int(round(float(sample_rate) * (head_ms / 1000.0)))))
    head = arr[:head_samples]
    tail = arr[head_samples:]
    first_100ms_rms = float(np.sqrt(np.mean(np.square(head)))) if head.size > 0 else 0.0
    rest_rms = float(np.sqrt(np.mean(np.square(tail)))) if tail.size > 0 else 0.0

    if rest_rms > 1e-6:
        ratio = first_100ms_rms / rest_rms
    else:
        ratio = 1.0 if first_100ms_rms > 0.0 else 0.0

    edge_samples = min(head.size, max(1, int(round(float(sample_rate) * 0.02))))
    edge_rms = float(np.sqrt(np.mean(np.square(arr[:edge_samples]))))
    if rest_rms > 1e-4 and edge_rms >= max(0.02, 0.70 * rest_rms):
        estimate = "possible_start_clipping (speech hits immediately at sample 0)"
    elif rest_rms > 1e-4 and ratio < 0.08:
        estimate = "low_preroll_energy (quiet lead-in before speech)"
    else:
        estimate = "ok (pre-roll leads cleanly into first word)"

    return ClipMetrics(
        duration_s=duration_s,
        peak=peak,
        rms=rms,
        first_100ms_rms=first_100ms_rms,
        rest_rms=rest_rms,
        first_word_ratio=ratio,
        start_clip_estimate=estimate,
    )


def resolve_device_arg(device_arg: str | None) -> int | str | None:
    """Resolve CLI --device argument (index or substring name) to a PortAudio device."""
    if device_arg is None:
        return None
    stripped = device_arg.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        pass

    try:
        devices = list(sd.query_devices())
    except Exception:
        return stripped
    needle = stripped.lower()
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        if needle in str(dev.get("name", "")).lower():
            return idx
    return stripped


def list_input_devices() -> list[tuple[int, str, float]]:
    """Return available PortAudio input devices as (index, name, default_samplerate)."""
    out: list[tuple[int, str, float]] = []
    for idx, dev in enumerate(sd.query_devices()):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        out.append((idx, str(dev.get("name", f"Device {idx}")), float(dev.get("default_samplerate", 16000.0))))
    return out


def run_audio_check(
    config_path: Path,
    *,
    device_arg: str | None = None,
    keep: bool = False,
    count: int = 10,
    debug_dir: Path = DEFAULT_DEBUG_DIR,
    prompts: Sequence[str] = CHECK_PROMPTS,
    input_fn: Callable[[str], str] = input,
) -> list[ClipMetrics]:
    """Record ``count`` commands with one persistent stream, inspect metrics, and clean debug WAVs."""
    cfg: AppConfig = load_config(config_path)
    resolved_device = resolve_device_arg(device_arg)
    vad = SileroVAD(cfg.vad, cfg.audio)
    vad.warmup()

    target_count = max(1, count)
    debug_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    results: list[ClipMetrics] = []

    capture = AudioCapture(cfg.audio, device=resolved_device)
    try:
        capture.start(reason="audio_check")
        print(
            f"[AudioCheck] Device='{capture.active_device_name or resolved_device or 'default'}' "
            f"| hw_rate={capture.active_sample_rate} Hz | output_rate={cfg.audio.sample_rate} Hz "
            f"| pre_roll={cfg.audio.pre_roll_seconds:.2f}s | stream_opens={capture.open_count}"
        )

        for idx in range(target_count):
            prompt = prompts[idx % len(prompts)]
            input_fn(f"\n[{idx + 1}/{target_count}] Press Enter and say: \"{prompt}\"")
            capture.drain_pending(clear_ring=False)
            pre_roll = capture.get_pre_roll(cfg.audio.pre_roll_seconds)
            try:
                audio = vad.record_utterance(capture, initial_audio=pre_roll)
            finally:
                clear_audio_buffer(pre_roll)

            if audio is None or audio.size == 0:
                print(f"[{idx + 1}/{target_count}] No speech detected.")
                continue

            try:
                clip_path = debug_dir / f"audio_check_{idx + 1:02d}.wav"
                save_wav_pcm16(clip_path, audio, cfg.audio.sample_rate)
                saved_paths.append(clip_path)

                metrics = analyze_clip(audio, cfg.audio.sample_rate)
                results.append(metrics)
                print(
                    f"[{idx + 1}/{target_count}] file={clip_path.name} | "
                    f"device='{capture.active_device_name or 'default'}' ({capture.active_sample_rate} Hz) | "
                    f"duration={metrics.duration_s:.2f}s | peak={metrics.peak:.4f} | rms={metrics.rms:.4f} | "
                    f"first100ms_rms={metrics.first_100ms_rms:.4f} | rest_rms={metrics.rest_rms:.4f} | "
                    f"ratio={metrics.first_word_ratio:.2f} | start={metrics.start_clip_estimate}"
                )
            finally:
                clear_audio_buffer(audio)

        print(
            f"\n[AudioCheck Summary] clips={len(results)}/{target_count} | "
            f"stream_opens={capture.open_count} | reopens={capture.reopen_count}"
        )
        return results
    finally:
        capture.stop()
        if not keep:
            deleted = 0
            for path in saved_paths:
                try:
                    path.unlink(missing_ok=True)
                    deleted += 1
                except OSError:
                    pass
            if deleted:
                print(f"[AudioCheck] Deleted {deleted} temporary clip(s) from {debug_dir} (pass --keep to retain).")
        elif saved_paths:
            print(f"[AudioCheck] Kept {len(saved_paths)} clip(s) in {debug_dir}.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Swiby mic quality and first-word clipping.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Input device index or name substring (e.g. CMF Buds vs Intel Array)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of commands to capture (default: 10)",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep recorded WAV clips in debug/ instead of deleting them",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available input devices and exit",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.list_devices:
        for dev_idx, dev_name, dev_sr in list_input_devices():
            print(f"[{dev_idx}] {dev_name} ({int(round(dev_sr))} Hz)")
    else:
        run_audio_check(
            args.config,
            device_arg=args.device,
            keep=args.keep,
            count=args.count,
        )
