"""Evaluate speaker verification FAR/FRR across data/eval/me and data/eval/others."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Sequence
import wave

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.audio import clear_audio_buffer
from core.config import load_config
from security.speaker_id import SpeakerVerifier, cosine_similarity

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_ME_DIR = PROJECT_ROOT / "data" / "eval" / "me"
DEFAULT_OTHERS_DIR = PROJECT_ROOT / "data" / "eval" / "others"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "speaker_eval.md"


@dataclass(frozen=True)
class ScoreDistribution:
    """Summary statistics for a set of cosine similarity scores."""

    count: int
    minimum: float
    maximum: float
    mean: float
    std: float
    p10: float
    p50: float
    p90: float


@dataclass(frozen=True)
class ThresholdMetrics:
    """False Accept Rate and False Reject Rate at a single cosine threshold."""

    threshold: float
    far: float
    frr: float
    eer_midpoint: float
    abs_diff: float


@dataclass(frozen=True)
class EvaluationSummary:
    """Full threshold sweep output and Equal Error Rate recommendation."""

    me_scores: tuple[float, ...]
    other_scores: tuple[float, ...]
    me_dist: ScoreDistribution
    other_dist: ScoreDistribution
    sweep: tuple[ThresholdMetrics, ...]
    recommended_threshold: float
    recommended_high_threshold: float
    eer: float


def load_wav_mono_16k(wav_path: Path, target_sample_rate: int = 16000) -> np.ndarray:
    """Load an uncompressed PCM WAV file as mono float32 samples at target_sample_rate."""
    resolved = wav_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"WAV file not found: {resolved}")

    with wave.open(str(resolved), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_sr = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    if sampwidth == 1:
        samples = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if src_sr != target_sample_rate and samples.size > 0:
        new_len = max(1, round(samples.size * target_sample_rate / src_sr))
        old_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
        new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        samples = np.interp(new_x, old_x, samples).astype(np.float32)

    return np.ascontiguousarray(samples, dtype=np.float32)


def list_wav_clips(folder: Path) -> list[Path]:
    """Return sorted .wav files in folder; raises if missing or empty."""
    resolved = folder.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Evaluation folder not found: {resolved}")
    clips = sorted(p for p in resolved.rglob("*.wav") if p.is_file())
    if not clips:
        raise ValueError(f"No .wav clips found in evaluation folder: {resolved}")
    return clips


def compute_score_distribution(scores: Sequence[float]) -> ScoreDistribution:
    """Compute summary statistics and percentiles for similarity scores."""
    if not scores:
        raise ValueError("Score list cannot be empty.")
    arr = np.asarray(scores, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return ScoreDistribution(
        count=int(arr.size),
        minimum=float(np.min(arr)),
        maximum=float(np.max(arr)),
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        p10=float(p10),
        p50=float(p50),
        p90=float(p90),
    )


def sweep_thresholds(
    me_scores: Sequence[float],
    other_scores: Sequence[float],
    start: float = 0.20,
    stop: float = 0.80,
    step: float = 0.05,
) -> list[ThresholdMetrics]:
    """Evaluate FAR and FRR across [start, stop] in step increments."""
    if not me_scores or not other_scores:
        raise ValueError("Both owner and other-speaker score lists must be non-empty.")

    thresholds: list[float] = []
    cur = start
    while cur <= stop + 1e-9:
        thresholds.append(round(cur, 4))
        cur += step

    results: list[ThresholdMetrics] = []
    n_me = float(len(me_scores))
    n_other = float(len(other_scores))
    for t in thresholds:
        far = sum(1 for s in other_scores if s >= t) / n_other
        frr = sum(1 for s in me_scores if s < t) / n_me
        results.append(
            ThresholdMetrics(
                threshold=t,
                far=far,
                frr=frr,
                eer_midpoint=(far + frr) / 2.0,
                abs_diff=abs(far - frr),
            )
        )
    return results


def recommend_eer_threshold(sweep: Sequence[ThresholdMetrics]) -> ThresholdMetrics:
    """Select the midpoint among sweep thresholds tied at minimum |FAR - FRR| and error."""
    if not sweep:
        raise ValueError("Threshold sweep cannot be empty.")
    best_key = min(
        (round(item.abs_diff, 8), round(item.eer_midpoint, 8)) for item in sweep
    )
    tied = [
        item
        for item in sweep
        if (round(item.abs_diff, 8), round(item.eer_midpoint, 8)) == best_key
    ]
    return tied[len(tied) // 2]


def format_eval_markdown(
    summary: EvaluationSummary,
    me_dir: Path,
    others_dir: Path,
    enroll_spread: tuple[float, float] | None = None,
) -> str:
    """Render evaluation metrics and EER threshold recommendation as Markdown."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Speaker Verification Threshold Evaluation",
        "",
        f"- Generated: `{now_str}`",
        f"- Owner clips (`{me_dir}`): **{summary.me_dist.count}**",
        f"- Other-speaker clips (`{others_dir}`): **{summary.other_dist.count}**",
    ]
    if enroll_spread is not None:
        lines.append(
            f"- Enrolled voiceprint clip spread: `mean={enroll_spread[0]:.4f}`, `std={enroll_spread[1]:.4f}`"
        )
    lines.extend(
        [
            "",
            "## Score Distributions",
            "",
            "| Group | Count | Min | P10 | Median (P50) | Mean | Std | P90 | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| Owner (`me`) | {summary.me_dist.count} | {summary.me_dist.minimum:.4f} | "
                f"{summary.me_dist.p10:.4f} | {summary.me_dist.p50:.4f} | "
                f"{summary.me_dist.mean:.4f} | {summary.me_dist.std:.4f} | "
                f"{summary.me_dist.p90:.4f} | {summary.me_dist.maximum:.4f} |"
            ),
            (
                f"| Others (`others`) | {summary.other_dist.count} | {summary.other_dist.minimum:.4f} | "
                f"{summary.other_dist.p10:.4f} | {summary.other_dist.p50:.4f} | "
                f"{summary.other_dist.mean:.4f} | {summary.other_dist.std:.4f} | "
                f"{summary.other_dist.p90:.4f} | {summary.other_dist.maximum:.4f} |"
            ),
            "",
            "## Threshold Sweep (0.20 to 0.80, step 0.05)",
            "",
            "| Threshold | FAR (Others Accepted) | FRR (Owner Rejected) | |FAR - FRR| |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.sweep:
        marker = " **(EER)**" if abs(row.threshold - summary.recommended_threshold) < 1e-6 else ""
        lines.append(
            f"| {row.threshold:.2f}{marker} | {row.far:.2%} | {row.frr:.2%} | {row.abs_diff:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- **Equal Error Rate (EER)**: `{summary.eer:.2%}` at threshold **`{summary.recommended_threshold:.2f}`**",
            f"- Recommended `security.speaker_threshold`: **`{summary.recommended_threshold:.2f}`**",
            f"- Recommended `security.speaker_high_threshold`: **`{summary.recommended_high_threshold:.2f}`**",
            "",
            "Update `config/settings.yaml` with these evaluated values rather than guessing.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_folders(
    config_path: Path = DEFAULT_CONFIG_PATH,
    me_dir: Path = DEFAULT_ME_DIR,
    others_dir: Path = DEFAULT_OTHERS_DIR,
    output_path: Path = DEFAULT_REPORT_PATH,
    verifier: SpeakerVerifier | None = None,
) -> EvaluationSummary:
    """Score owner vs. impostor folders, compute FAR/FRR/EER, and write docs/speaker_eval.md."""
    cfg = load_config(config_path)
    me_clips = list_wav_clips(me_dir)
    other_clips = list_wav_clips(others_dir)
    active_verifier = verifier if verifier is not None else SpeakerVerifier(cfg.security)
    record = active_verifier.load_voiceprint_record()
    if record is None:
        raise RuntimeError(
            "No enrolled encrypted voiceprint found in OS keyring. Run scripts/enroll_speaker.py first."
        )
    active_verifier.warmup()

    def _score_folder(clips: Sequence[Path]) -> list[float]:
        scores: list[float] = []
        for wav_path in clips:
            samples = load_wav_mono_16k(wav_path, target_sample_rate=cfg.audio.sample_rate)
            try:
                emb = active_verifier.embed(samples)
            finally:
                clear_audio_buffer(samples)
            scores.append(cosine_similarity(emb, record.centroid))
        return scores

    me_scores = _score_folder(me_clips)
    other_scores = _score_folder(other_clips)

    me_dist = compute_score_distribution(me_scores)
    other_dist = compute_score_distribution(other_scores)
    sweep = sweep_thresholds(me_scores, other_scores, start=0.20, stop=0.80, step=0.05)
    best = recommend_eer_threshold(sweep)

    rec_base = round(best.threshold, 2)
    rec_high = round(min(0.85, rec_base + 0.15), 2)
    summary = EvaluationSummary(
        me_scores=tuple(me_scores),
        other_scores=tuple(other_scores),
        me_dist=me_dist,
        other_dist=other_dist,
        sweep=tuple(sweep),
        recommended_threshold=rec_base,
        recommended_high_threshold=rec_high,
        eer=best.eer_midpoint,
    )

    report = format_eval_markdown(
        summary,
        me_dir=me_dir,
        others_dir=others_dir,
        enroll_spread=(record.spread_mean, record.spread_std),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print("\n=== Speaker Verification Evaluation ===")
    print(f"Owner ({me_dist.count} clips): min={me_dist.minimum:.4f}, mean={me_dist.mean:.4f}, std={me_dist.std:.4f}, max={me_dist.maximum:.4f}")
    print(f"Others ({other_dist.count} clips): min={other_dist.minimum:.4f}, mean={other_dist.mean:.4f}, std={other_dist.std:.4f}, max={other_dist.maximum:.4f}")
    print("\nThreshold |   FAR  |   FRR")
    print("----------+--------+-------")
    for row in sweep:
        tag = "  <-- EER" if abs(row.threshold - rec_base) < 1e-6 else ""
        print(f"  {row.threshold:.2f}    | {row.far:5.1%} | {row.frr:5.1%}{tag}")
    print(f"\nRecommended speaker_threshold={rec_base:.2f}, speaker_high_threshold={rec_high:.2f} (EER={summary.eer:.2%})")
    print(f"Wrote evaluation report to {output_path}")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate FAR/FRR/EER across owner and impostor WAV clip folders"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--me-dir",
        type=Path,
        default=DEFAULT_ME_DIR,
        help="Folder containing owner WAV clips",
    )
    parser.add_argument(
        "--others-dir",
        type=Path,
        default=DEFAULT_OTHERS_DIR,
        help="Folder containing non-owner WAV clips",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Markdown report path (default: docs/speaker_eval.md)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        evaluate_folders(
            config_path=args.config,
            me_dir=args.me_dir,
            others_dir=args.others_dir,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[Eval] Cannot run threshold evaluation: {exc}", file=sys.stderr)
        print(
            "[Eval] Add uncompressed .wav voice clips into:\n"
            f"  - Owner clips : {args.me_dir}\n"
            f"  - Other clips : {args.others_dir}",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
