"""Offline speaker verification using SpeechBrain ECAPA-TDNN and OS keyring storage."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import logging
import secrets
import struct
from typing import Protocol, Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

from core.config import SecurityConfig

logger = logging.getLogger(__name__)

# Windows Credential Manager enforces a 2,560-byte limit on UTF-16LE secret blobs.
_MAX_KEYRING_UTF16_BYTES = 2560
_VOICEPRINT_MAGIC = b"SWV1"
_VOICEPRINT_AAD = b"swiby.voiceprint.v1"
_SALT_LEN = 16
_NONCE_LEN = 12
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_MAXMEM = 32 * 1024 * 1024


class SpeakerEncoderBackend(Protocol):
    """Protocol for extracting raw speaker embeddings from 16 kHz mono float32 audio."""

    def encode(self, audio: np.ndarray) -> np.ndarray:
        """Return a 1D speaker embedding vector."""


class KeyringBackend(Protocol):
    """Protocol abstracting OS keyring operations for testability."""

    def get_password(self, service_name: str, username: str) -> str | None:
        """Retrieve a secret from the OS keyring."""

    def set_password(self, service_name: str, username: str, password: str) -> None:
        """Store a secret in the OS keyring."""

    def delete_password(self, service_name: str, username: str) -> None:
        """Delete a secret from the OS keyring."""


@dataclass(frozen=True)
class VoiceprintRecord:
    """Enrolled owner voiceprint centroid paired with intra-speaker similarity spread."""

    centroid: np.ndarray
    spread_mean: float = 1.0
    spread_std: float = 0.0


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying one spoken utterance against the enrolled voiceprint."""

    verified: bool
    score: float
    threshold: float
    enrolled: bool = True
    high_confidence: bool = False


class _KeyringAdapter:
    """Lazy wrapper around the keyring library (Windows Credential Manager DPAPI)."""

    def get_password(self, service_name: str, username: str) -> str | None:
        import keyring

        return keyring.get_password(service_name, username)

    def set_password(self, service_name: str, username: str, password: str) -> None:
        import keyring

        keyring.set_password(service_name, username, password)

    def delete_password(self, service_name: str, username: str) -> None:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(service_name, username)
        except PasswordDeleteError:
            pass


class _SpeechBrainEncoder:
    """SpeechBrain ECAPA-TDNN speaker embedding extractor (CPU, offline after fetch)."""

    def __init__(self, config: SecurityConfig) -> None:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self._torch = torch
        config.speaker_model_dir.mkdir(parents=True, exist_ok=True)
        self._classifier = EncoderClassifier.from_hparams(
            source=config.speaker_model_source,
            savedir=str(config.speaker_model_dir),
            run_opts={"device": config.speaker_device},
            local_strategy=LocalStrategy.COPY,
        )

    def encode(self, audio: np.ndarray) -> np.ndarray:
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        with self._torch.no_grad():
            wav_tensor = self._torch.from_numpy(samples).unsqueeze(0)
            embedding = self._classifier.encode_batch(wav_tensor)
            return embedding.squeeze().detach().cpu().numpy().astype(np.float32)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy of a 1D vector."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1D vectors."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.size == 0 or va.size != vb.size:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def average_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """L2-normalize individual embeddings, average them, and L2-normalize the centroid."""
    if not embeddings:
        raise ValueError("Cannot average an empty list of embeddings.")
    normalized = [l2_normalize(emb) for emb in embeddings]
    stacked = np.stack(normalized, axis=0)
    centroid = np.mean(stacked, axis=0)
    return l2_normalize(centroid)


def compute_embedding_spread(
    embeddings: Sequence[np.ndarray], centroid: np.ndarray
) -> tuple[float, float]:
    """Return (mean, std) of cosine similarity between each clip and the centroid."""
    if not embeddings:
        raise ValueError("Cannot compute spread of an empty list of embeddings.")
    scores = [cosine_similarity(l2_normalize(emb), centroid) for emb in embeddings]
    return float(np.mean(scores)), float(np.std(scores))


def encode_voiceprint(vector: np.ndarray) -> str:
    """Serialize a float32 embedding as compact base64."""
    raw = l2_normalize(vector).astype(np.float32).tobytes()
    encoded = base64.b64encode(raw).decode("ascii")
    if len(encoded) * 2 > _MAX_KEYRING_UTF16_BYTES:
        raise ValueError("Serialized voiceprint exceeds Windows keyring blob size limit.")
    return encoded


def decode_voiceprint(encoded: str) -> np.ndarray:
    """Deserialize a base64 float32 voiceprint."""
    raw = base64.b64decode(encoded.encode("ascii"))
    return l2_normalize(np.frombuffer(raw, dtype=np.float32))


def derive_voiceprint_key(master_secret: str, salt: bytes) -> bytes:
    """Derive a 256-bit AES key from a keyring master secret via scrypt."""
    if not master_secret:
        raise ValueError("Master secret cannot be empty.")
    return hashlib.scrypt(
        master_secret.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=32,
    )


def encrypt_voiceprint_record(record: VoiceprintRecord, master_secret: str) -> str:
    """Encrypt VoiceprintRecord (centroid + spread) with AES-256-GCM for keyring storage."""
    centroid = l2_normalize(record.centroid).astype(np.float32)
    payload = struct.pack("<ff", float(record.spread_mean), float(record.spread_std)) + centroid.tobytes()
    salt = secrets.token_bytes(_SALT_LEN)
    nonce = secrets.token_bytes(_NONCE_LEN)
    key = derive_voiceprint_key(master_secret, salt)
    ciphertext = AESGCM(key).encrypt(nonce, payload, _VOICEPRINT_AAD)
    envelope = _VOICEPRINT_MAGIC + salt + nonce + ciphertext
    encoded = base64.b64encode(envelope).decode("ascii")
    if len(encoded) * 2 > _MAX_KEYRING_UTF16_BYTES:
        raise ValueError("Encrypted voiceprint exceeds Windows keyring blob size limit.")
    return encoded


def decrypt_voiceprint_record(encoded: str, master_secret: str) -> VoiceprintRecord:
    """Decrypt an AES-256-GCM voiceprint record retrieved from the OS keyring."""
    try:
        envelope = base64.b64decode(encoded.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("Corrupt encrypted voiceprint encoding.") from exc

    min_len = len(_VOICEPRINT_MAGIC) + _SALT_LEN + _NONCE_LEN + 8 + 16
    if len(envelope) < min_len or not envelope.startswith(_VOICEPRINT_MAGIC):
        raise ValueError("Unsupported or malformed voiceprint envelope.")

    offset = len(_VOICEPRINT_MAGIC)
    salt = envelope[offset : offset + _SALT_LEN]
    offset += _SALT_LEN
    nonce = envelope[offset : offset + _NONCE_LEN]
    offset += _NONCE_LEN
    ciphertext = envelope[offset:]

    key = derive_voiceprint_key(master_secret, salt)
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, _VOICEPRINT_AAD)
    except InvalidTag as exc:
        raise ValueError("Voiceprint authentication tag verification failed.") from exc

    if len(plaintext) <= 8 or (len(plaintext) - 8) % 4 != 0:
        raise ValueError("Decrypted voiceprint payload has invalid length.")
    spread_mean, spread_std = struct.unpack("<ff", plaintext[:8])
    centroid = l2_normalize(np.frombuffer(plaintext[8:], dtype=np.float32))
    return VoiceprintRecord(
        centroid=centroid,
        spread_mean=float(spread_mean),
        spread_std=float(spread_std),
    )


class SpeakerVerifier:
    """Enrolls and verifies the owner's voiceprint using ECAPA-TDNN + OS keyring."""

    def __init__(
        self,
        config: SecurityConfig,
        encoder: SpeakerEncoderBackend | None = None,
        keyring_backend: KeyringBackend | None = None,
    ) -> None:
        self._config = config
        self._encoder: SpeakerEncoderBackend | None = encoder
        self._keyring: KeyringBackend = (
            keyring_backend if keyring_backend is not None else _KeyringAdapter()
        )

    def _get_encoder(self) -> SpeakerEncoderBackend:
        if self._encoder is None:
            self._encoder = _SpeechBrainEncoder(self._config)
        return self._encoder

    def warmup(self) -> None:
        """Eagerly load the SpeechBrain ECAPA-TDNN model."""
        self._get_encoder()

    def embed(self, audio: np.ndarray) -> np.ndarray:
        """Extract an L2-normalized speaker embedding from 16 kHz float32 audio."""
        if audio.size == 0:
            raise ValueError("Cannot extract speaker embedding from empty audio.")
        raw_embedding = self._get_encoder().encode(audio)
        return l2_normalize(raw_embedding)

    def _get_or_create_master_secret(self) -> str:
        secret = self._keyring.get_password(
            self._config.keyring_service,
            self._config.keyring_master_key_username,
        )
        if not secret:
            secret = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")
            self._keyring.set_password(
                self._config.keyring_service,
                self._config.keyring_master_key_username,
                secret,
            )
        return secret

    def load_voiceprint_record(self) -> VoiceprintRecord | None:
        """Load and decrypt the enrolled VoiceprintRecord from the OS keyring."""
        encoded = self._keyring.get_password(
            self._config.keyring_service,
            self._config.keyring_username,
        )
        if not encoded:
            return None
        master_secret = self._keyring.get_password(
            self._config.keyring_service,
            self._config.keyring_master_key_username,
        )
        if not master_secret:
            logger.warning("Missing keyring master key for stored voiceprint; re-enroll required.")
            return None
        try:
            return decrypt_voiceprint_record(encoded, master_secret)
        except ValueError as exc:
            logger.warning("Could not decrypt stored voiceprint (%s); re-enroll required.", exc)
            return None

    def load_voiceprint(self) -> np.ndarray | None:
        """Load the enrolled centroid vector from the OS keyring, or None."""
        record = self.load_voiceprint_record()
        return record.centroid if record is not None else None

    def has_voiceprint(self) -> bool:
        """Return True if an owner voiceprint is stored in the OS keyring."""
        return self.load_voiceprint_record() is not None

    def delete_voiceprint(self) -> None:
        """Remove the stored voiceprint and encryption secret from the OS keyring."""
        self._keyring.delete_password(
            self._config.keyring_service,
            self._config.keyring_username,
        )
        self._keyring.delete_password(
            self._config.keyring_service,
            self._config.keyring_master_key_username,
        )

    def enroll_embeddings(self, embeddings: Sequence[np.ndarray]) -> np.ndarray:
        """Average enrollment embeddings, measure spread, encrypt, and store in keyring."""
        voiceprint = average_embeddings(embeddings)
        spread_mean, spread_std = compute_embedding_spread(embeddings, voiceprint)
        master_secret = self._get_or_create_master_secret()
        encrypted = encrypt_voiceprint_record(
            VoiceprintRecord(
                centroid=voiceprint,
                spread_mean=spread_mean,
                spread_std=spread_std,
            ),
            master_secret,
        )
        self._keyring.set_password(
            self._config.keyring_service,
            self._config.keyring_username,
            encrypted,
        )
        return voiceprint

    def verify(self, audio: np.ndarray) -> VerificationResult:
        """Verify spoken audio against the stored voiceprint using cosine similarity."""
        voiceprint = self.load_voiceprint()
        if voiceprint is None:
            logger.warning("No enrolled voiceprint found in keyring; denying utterance.")
            return VerificationResult(
                verified=False,
                score=0.0,
                threshold=self._config.speaker_threshold,
                enrolled=False,
            )

        if audio.size == 0:
            return VerificationResult(
                verified=False,
                score=0.0,
                threshold=self._config.speaker_threshold,
                enrolled=True,
            )

        embedding = self.embed(audio)
        score = cosine_similarity(embedding, voiceprint)
        return VerificationResult(
            verified=(score >= self._config.speaker_threshold),
            score=score,
            threshold=self._config.speaker_threshold,
            enrolled=True,
            high_confidence=(score >= self._config.speaker_high_threshold),
        )
