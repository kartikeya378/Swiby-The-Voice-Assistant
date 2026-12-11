"""Tests for encrypted SpeakerVerifier storage, enrollment quality gates, and threshold sweep."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import wave

import numpy as np
import pytest

from core.config import SecurityConfig
from scripts.enroll_speaker import ENROLLMENT_PHRASES, assess_clip_quality
from scripts.test_speaker_threshold import (
    evaluate_folders,
    load_wav_mono_16k,
    recommend_eer_threshold,
    sweep_thresholds,
)
from security.speaker_id import (
    SpeakerVerifier,
    VoiceprintRecord,
    _SpeechBrainEncoder,
    average_embeddings,
    compute_embedding_spread,
    cosine_similarity,
    decode_voiceprint,
    decrypt_voiceprint_record,
    encode_voiceprint,
    encrypt_voiceprint_record,
)


class _MemoryKeyring:
    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._store.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self._store[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self._store.pop((service_name, username), None)


class _FakeEncoder:
    def encode(self, audio: np.ndarray) -> np.ndarray:
        # Positive mean -> near [1, 0, ...], negative mean -> near [0, 1, ...]
        vec = np.zeros(192, dtype=np.float32)
        mean_val = float(np.mean(audio))
        if mean_val >= 0.0:
            vec[0] = 1.0
            vec[2] = abs(mean_val) * 0.1
        else:
            vec[1] = 1.0
        return vec


def _sec_cfg(threshold: float = 0.25, high_threshold: float = 0.45) -> SecurityConfig:
    return SecurityConfig(
        delete_audio_after_stt=True,
        speaker_verification_enabled=True,
        speaker_threshold=threshold,
        speaker_high_threshold=high_threshold,
    )


def test_encode_decode_and_encrypt_voiceprint_fit_windows_keyring_limit() -> None:
    vec = np.linspace(0.1, 1.0, num=192, dtype=np.float32)
    encoded = encode_voiceprint(vec)
    assert len(encoded) * 2 <= 2560
    decoded = decode_voiceprint(encoded)
    assert np.isclose(cosine_similarity(vec, decoded), 1.0, atol=1e-6)

    rec = VoiceprintRecord(centroid=vec, spread_mean=0.88, spread_std=0.04)
    encrypted = encrypt_voiceprint_record(rec, "test-master-secret")
    assert len(encrypted) * 2 <= 2560
    decrypted = decrypt_voiceprint_record(encrypted, "test-master-secret")
    assert np.isclose(cosine_similarity(vec, decrypted.centroid), 1.0, atol=1e-6)
    assert np.isclose(decrypted.spread_mean, 0.88, atol=1e-5)
    assert np.isclose(decrypted.spread_std, 0.04, atol=1e-5)

    with pytest.raises(ValueError):
        decrypt_voiceprint_record(encrypted, "wrong-master-secret")


def test_encrypted_enrollment_with_spread_and_verification() -> None:
    kr = _MemoryKeyring()
    verifier = SpeakerVerifier(_sec_cfg(threshold=0.5), encoder=_FakeEncoder(), keyring_backend=kr)

    assert verifier.has_voiceprint() is False
    un_enrolled = verifier.verify(np.ones(1600, dtype=np.float32))
    assert un_enrolled.verified is False
    assert un_enrolled.enrolled is False

    owner_samples = [verifier.embed(np.ones(1600, dtype=np.float32) * (0.2 + 0.05 * i)) for i in range(20)]
    centroid = verifier.enroll_embeddings(owner_samples)
    assert centroid.shape == (192,)
    assert verifier.has_voiceprint() is True

    # Verify encrypted voiceprint is stored in keyring alongside separate master secret.
    stored_blob = kr.get_password("swiby.speaker_id", "owner_voiceprint")
    stored_key = kr.get_password("swiby.speaker_id", "voiceprint_master_key")
    assert stored_blob is not None and stored_key is not None
    rec = verifier.load_voiceprint_record()
    assert rec is not None
    assert 0.9 <= rec.spread_mean <= 1.0
    assert rec.spread_std >= 0.0

    owner_res = verifier.verify(np.ones(1600, dtype=np.float32) * 0.5)
    assert owner_res.verified is True
    assert owner_res.high_confidence is True
    assert owner_res.score > 0.98

    other_res = verifier.verify(np.ones(1600, dtype=np.float32) * -0.5)
    assert other_res.verified is False
    assert other_res.score < 0.1

    verifier.delete_voiceprint()
    assert verifier.has_voiceprint() is False


def test_enrollment_phrases_and_clip_quality_gate() -> None:
    assert len(ENROLLMENT_PHRASES) == 20
    assert all("sweetie" not in phrase.lower() for phrase in ENROLLMENT_PHRASES)

    cfg = _sec_cfg()
    sr = 16000
    assert assess_clip_quality(np.ones(4000, dtype=np.float32) * 0.2, sr, cfg)[0] is False  # < 0.5s
    assert assess_clip_quality(np.ones(16000, dtype=np.float32) * 0.005, sr, cfg)[0] is False  # quiet
    assert assess_clip_quality(np.ones(16000, dtype=np.float32) * 0.995, sr, cfg)[0] is False  # clipped
    assert assess_clip_quality(np.ones(16000, dtype=np.float32) * 0.25, sr, cfg) == (True, "ok")


def test_average_embeddings_and_spread() -> None:
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    centroid = average_embeddings([e1, e2])
    assert np.isclose(np.linalg.norm(centroid), 1.0, atol=1e-6)
    mean_s, std_s = compute_embedding_spread([e1, e2], centroid)
    assert np.isclose(mean_s, np.sqrt(0.5), atol=1e-5)
    assert std_s < 1e-5


def test_load_wav_mono_16k_converts_stereo_8khz(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    frames = np.array([1000, -1000, 2000, -2000], dtype=np.int16).tobytes()
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(frames)

    loaded = load_wav_mono_16k(wav_path, target_sample_rate=16000)
    assert loaded.dtype == np.float32
    assert loaded.shape == (4,)


def test_speechbrain_encoder_uses_copy_local_strategy(tmp_path: Path) -> None:
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    cfg = SecurityConfig(
        delete_audio_after_stt=True,
        speaker_verification_enabled=True,
        speaker_model_dir=tmp_path / "speaker_ecapa",
    )
    with patch.object(EncoderClassifier, "from_hparams", return_value=object()) as mock_from:
        _SpeechBrainEncoder(cfg)

    mock_from.assert_called_once()
    assert mock_from.call_args.kwargs["local_strategy"] == LocalStrategy.COPY


def test_sweep_thresholds_and_evaluate_folders_writes_report(tmp_path: Path) -> None:
    sweep = sweep_thresholds([0.65, 0.72, 0.80], [0.15, 0.25, 0.35], start=0.20, stop=0.80, step=0.05)
    assert len(sweep) == 13
    assert sweep[0].threshold == 0.20
    assert sweep[-1].threshold == 0.80
    eer = recommend_eer_threshold(sweep)
    assert eer.threshold == 0.55

    # Even with wide separation ([0.20..0.55] all 0% FAR/FRR), pick center instead of 0.20 edge.
    wide_sweep = sweep_thresholds([0.57, 0.65, 0.74], [0.02, 0.08, 0.14], start=0.20, stop=0.80, step=0.05)
    assert recommend_eer_threshold(wide_sweep).threshold == 0.40

    me_dir = tmp_path / "data" / "eval" / "me"
    others_dir = tmp_path / "data" / "eval" / "others"
    me_dir.mkdir(parents=True)
    others_dir.mkdir(parents=True)

    for idx, amp in enumerate((8000, 9000, 10000)):
        with wave.open(str(me_dir / f"me_{idx}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.full(1600, amp, dtype=np.int16).tobytes())

    for idx, amp in enumerate((-8000, -9000, -10000)):
        with wave.open(str(others_dir / f"other_{idx}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.full(1600, amp, dtype=np.int16).tobytes())

    cfg_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    from core.config import load_config

    cfg = load_config(cfg_path)
    verifier = SpeakerVerifier(cfg.security, encoder=_FakeEncoder(), keyring_backend=_MemoryKeyring())
    verifier.enroll_embeddings([verifier.embed(np.ones(1600, dtype=np.float32))])

    report_path = tmp_path / "docs" / "speaker_eval.md"
    summary = evaluate_folders(
        config_path=cfg_path,
        me_dir=me_dir,
        others_dir=others_dir,
        output_path=report_path,
        verifier=verifier,
    )
    assert summary.me_dist.count == 3
    assert summary.other_dist.count == 3
    assert summary.eer == 0.0
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Equal Error Rate" in report_text
    assert "| 0.20" in report_text and "| 0.80" in report_text
