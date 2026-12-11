"""Typed YAML configuration loader and validator for Swiby."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AudioConfig:
    """Microphone capture and speaker playback settings."""

    sample_rate: int
    channels: int
    dtype: str
    block_size: int
    input_device: int | str | None
    output_device: int | str | None
    max_record_seconds: float
    auto_adapt_devices: bool = True
    device_check_interval_s: float = 3.0
    normalize_target_peak: float = 0.7
    normalize_max_gain: float = 6.0
    pre_roll_seconds: float = 0.6
    ring_buffer_seconds: float = 2.0


@dataclass(frozen=True)
class HotkeyConfig:
    """Push-to-talk and hard-mute hotkey settings."""

    push_to_talk: str
    hard_mute: str | None = None


@dataclass(frozen=True)
class WakeConfig:
    """Wake-word detection settings ('openwakeword' or 'vad_stt')."""

    enabled: bool
    backend: str
    model_path: str
    inference_framework: str
    threshold: float | None = 0.5
    sensitivity: float = 0.5
    cooldown_seconds: float = 2.0
    pre_roll_seconds: float = 0.5

    @property
    def engine(self) -> str:
        """Backwards-compatible alias for wake.backend."""
        return self.backend


@dataclass(frozen=True)
class VadConfig:
    """Silero VAD speech start/end detection thresholds."""

    threshold: float
    min_speech_ms: int
    min_silence_ms: int
    speech_pad_ms: int
    no_speech_timeout_s: float
    min_speech_peak: float = 0.015


@dataclass(frozen=True)
class SttConfig:
    """faster-whisper offline speech-to-text settings."""

    model_size: str
    device: str
    compute_type: str
    language: str | None
    beam_size: int
    initial_prompt: str | None = None
    hotwords: str | None = None
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.5


@dataclass(frozen=True)
class TtsConfig:
    """Piper primary TTS and pyttsx3 fallback settings."""

    engine: str
    fallback_engine: str
    piper_model_path: Path
    piper_config_path: Path
    pyttsx3_rate: int
    pyttsx3_volume: float


@dataclass(frozen=True)
class SecurityConfig:
    """Audio-handling, speaker verification, keyring, and audit log settings."""

    delete_audio_after_stt: bool
    speaker_verification_enabled: bool = False
    speaker_threshold: float = 0.22
    speaker_high_threshold: float = 0.45
    max_failed_verifications: int = 4
    lockout_cooldown_seconds: tuple[int, ...] = (30, 120, 600)
    lockout_password_username: str = "lockout_password"
    pin_username: str = "high_risk_pin"
    keyring_master_key_username: str = "voiceprint_master_key"
    speaker_model_source: str = "speechbrain/spkrec-ecapa-voxceleb"
    speaker_model_dir: Path = Path("models/speaker_ecapa")
    speaker_device: str = "cpu"
    keyring_service: str = "swiby.speaker_id"
    keyring_username: str = "owner_voiceprint"
    enrollment_phrases_count: int = 20
    min_enroll_peak: float = 0.03
    max_enroll_clip_peak: float = 0.99
    min_enroll_seconds: float = 0.5
    audit_log_path: Path = Path("logs/audit.jsonl")


@dataclass(frozen=True)
class DebugConfig:
    """Opt-in local troubleshooting settings."""

    save_last_wav: bool
    last_wav_path: Path


@dataclass(frozen=True)
class NluConfig:
    """Vocabulary correction, fuzzy matching, MiniLM routing, and exit settings."""

    vocabulary_path: Path
    wake_word_threshold: float
    fuzzy_threshold: float
    metaphone_min_score: float
    metaphone_bonus: float
    min_token_length: int
    intents_path: Path = Path("config/intents.yaml")
    rapidfuzz_threshold: float = 0.82
    semantic_threshold: float = 0.62
    low_confidence_threshold: float = 0.40
    minilm_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    minilm_cache_dir: Path = Path("models/minilm")
    exit_phrases: tuple[str, ...] = ("bye", "bye bye", "bye-bye", "goodbye")
    speak_on_exit: bool = False
    followup_window_seconds: float = 8.0
    filler_words: tuple[str, ...] = (
        "all set",
        "and then",
        "can you",
        "could you",
        "would you",
        "then",
        "now",
        "okay",
        "ok",
        "so",
        "hey",
        "hi",
        "hello",
        "please",
        "um",
        "uh",
        "kindly",
    )


@dataclass(frozen=True)
class KbConfig:
    """Local SQLite/SQLCipher + FTS5 + sqlite-vec knowledge base settings."""

    db_path: Path
    encrypted: bool = False
    keyring_service: str = "swiby.kb"
    keyring_key_username: str = "kb_sqlcipher_key"
    minilm_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    minilm_cache_dir: Path = Path("models/minilm")
    embedding_dim: int = 384
    fts_weight: float = 0.45
    vector_weight: float = 0.55


@dataclass(frozen=True)
class KnowledgeConfig:
    """Document indexing and semantic memory settings for KnowledgeAgent."""

    allowlist_path: Path = Path("config/allowlist.yaml")
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")
    chunk_size_chars: int = 600
    chunk_overlap_chars: int = 100
    max_file_size_mb: float = 10.0
    max_search_results: int = 5


@dataclass(frozen=True)
class SystemAgentConfig:
    """Allowlist and step sizes for SystemAgent."""

    allowlist_path: Path
    default_volume_step: int = 10
    default_brightness_step: int = 10


@dataclass(frozen=True)
class ProductivityConfig:
    """Defaults for ProductivityAgent timers, reminders, notes, and todos."""

    default_timer_minutes: int = 5


@dataclass(frozen=True)
class OrchestratorConfig:
    """Context memory, undo stack, verify/retry, and routines settings."""

    routines_path: Path = Path("config/routines.yaml")
    max_context_turns: int = 10
    max_undo_entries: int = 10
    retry_on_verify_failure: bool = True


@dataclass(frozen=True)
class WebAgentConfig:
    """Allowlisted no-key public web API settings and cache TTLs."""

    allowlist_path: Path = Path("config/allowlist.yaml")
    rss_feeds_path: Path = Path("config/rss_feeds.yaml")
    timeout_seconds: float = 10.0
    user_agent: str = "Swiby-OfflineAssistant/1.0 (+local-owner)"
    default_city: str = ""
    default_currency: str = ""
    weather_ttl_seconds: int = 3600
    news_ttl_seconds: int = 1800
    wikipedia_ttl_seconds: int = 604800
    currency_ttl_seconds: int = 21600
    search_ttl_seconds: int = 1800


@dataclass(frozen=True)
class MediaAgentConfig:
    """Allowlist, media-control, and video-resolver settings for MediaAgent."""

    allowlist_path: Path = Path("config/allowlist.yaml")
    default_volume_step: int = 10
    verify_attempts: int = 12
    verify_sleep_s: float = 0.25
    resolver_provider: str = "yt_dlp"
    resolver_timeout_seconds: float = 10.0
    resolver_cache_ttl_seconds: int = 1800
    resolver_max_results: int = 5
    media_session_ttl_seconds: int = 600
    replace_previous_window: bool = True
    single_playback: bool = True
    close_untracked_matches: bool = True
    window_track_timeout_seconds: float = 5.0
    window_close_wait_seconds: float = 2.0
    clarification_ttl_seconds: float = 30.0
    youtube_api_enabled: bool = False
    youtube_api_keyring_service: str = "swiby.media"
    youtube_api_keyring_username: str = "youtube_data_api_key"


@dataclass(frozen=True)
class AppConfig:
    """Top-level Swiby configuration."""

    audio: AudioConfig
    hotkey: HotkeyConfig
    wake: WakeConfig
    vad: VadConfig
    stt: SttConfig
    tts: TtsConfig
    security: SecurityConfig
    debug: DebugConfig
    nlu: NluConfig
    kb: KbConfig
    system: SystemAgentConfig
    productivity: ProductivityConfig
    orchestrator: OrchestratorConfig = OrchestratorConfig()
    web: WebAgentConfig = WebAgentConfig()
    knowledge: KnowledgeConfig = KnowledgeConfig()
    media: MediaAgentConfig = MediaAgentConfig()


def _require_section(data: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a required mapping section from the YAML payload."""
    section = data.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid config section: '{key}'")
    return section


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    """Resolve relative config paths against the project root."""
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _validate_config(cfg: AppConfig) -> None:
    """Validate audio, VAD, and TTS invariants at startup."""
    if cfg.audio.channels != 1:
        raise ValueError("audio.channels must be 1 (mono) for Silero VAD and Whisper.")
    expected_block = {16000: 512, 8000: 256}.get(cfg.audio.sample_rate)
    if expected_block is None:
        raise ValueError("audio.sample_rate must be 16000 or 8000 for Silero VAD.")
    if cfg.audio.block_size != expected_block:
        raise ValueError(
            f"audio.block_size must be {expected_block} for sample_rate={cfg.audio.sample_rate}."
        )
    if cfg.audio.max_record_seconds <= 0:
        raise ValueError("audio.max_record_seconds must be positive.")
    if cfg.audio.device_check_interval_s <= 0:
        raise ValueError("audio.device_check_interval_s must be positive.")
    if not 0.0 <= cfg.audio.normalize_target_peak <= 1.0:
        raise ValueError("audio.normalize_target_peak must be between 0.0 and 1.0.")
    if cfg.audio.normalize_max_gain < 1.0:
        raise ValueError("audio.normalize_max_gain must be >= 1.0.")
    if cfg.audio.pre_roll_seconds < 0.0:
        raise ValueError("audio.pre_roll_seconds must be non-negative.")
    if cfg.audio.ring_buffer_seconds < cfg.audio.pre_roll_seconds:
        raise ValueError("audio.ring_buffer_seconds must be >= audio.pre_roll_seconds.")
    if not 0.0 <= cfg.vad.threshold <= 1.0:
        raise ValueError("vad.threshold must be between 0.0 and 1.0.")
    if cfg.vad.min_speech_peak < 0.0:
        raise ValueError("vad.min_speech_peak must be non-negative.")
    if cfg.vad.no_speech_timeout_s <= 0:
        raise ValueError("vad.no_speech_timeout_s must be positive.")
    if not 0.0 <= cfg.tts.pyttsx3_volume <= 1.0:
        raise ValueError("tts.pyttsx3_volume must be between 0.0 and 1.0.")
    if cfg.wake.backend not in ("vad_stt", "openwakeword"):
        raise ValueError("wake.backend must be 'openwakeword' or 'vad_stt'.")
    if cfg.wake.threshold is not None and not 0.0 <= cfg.wake.threshold <= 1.0:
        raise ValueError("wake.threshold must be between 0.0 and 1.0.")
    if not 0.0 <= cfg.wake.sensitivity <= 1.0:
        raise ValueError("wake.sensitivity must be between 0.0 and 1.0.")
    if cfg.wake.cooldown_seconds < 0.0:
        raise ValueError("wake.cooldown_seconds must be non-negative.")
    if cfg.wake.pre_roll_seconds < 0.0:
        raise ValueError("wake.pre_roll_seconds must be non-negative.")
    for name, val in (
        ("nlu.wake_word_threshold", cfg.nlu.wake_word_threshold),
        ("nlu.fuzzy_threshold", cfg.nlu.fuzzy_threshold),
        ("nlu.metaphone_min_score", cfg.nlu.metaphone_min_score),
    ):
        if not 0.0 <= val <= 100.0:
            raise ValueError(f"{name} must be between 0.0 and 100.0.")
    if cfg.nlu.min_token_length < 1:
        raise ValueError("nlu.min_token_length must be >= 1.")
    for name, val in (
        ("nlu.rapidfuzz_threshold", cfg.nlu.rapidfuzz_threshold),
        ("nlu.semantic_threshold", cfg.nlu.semantic_threshold),
        ("nlu.low_confidence_threshold", cfg.nlu.low_confidence_threshold),
    ):
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0.")
    if cfg.nlu.low_confidence_threshold > cfg.nlu.semantic_threshold:
        raise ValueError("nlu.low_confidence_threshold must be <= nlu.semantic_threshold.")
    if not cfg.nlu.exit_phrases:
        raise ValueError("nlu.exit_phrases must not be empty.")
    if cfg.nlu.followup_window_seconds < 0.0:
        raise ValueError("nlu.followup_window_seconds must be non-negative.")
    if not -1.0 <= cfg.security.speaker_threshold <= 1.0:
        raise ValueError("security.speaker_threshold must be between -1.0 and 1.0.")
    if not -1.0 <= cfg.security.speaker_high_threshold <= 1.0:
        raise ValueError("security.speaker_high_threshold must be between -1.0 and 1.0.")
    if cfg.security.speaker_high_threshold < cfg.security.speaker_threshold:
        raise ValueError("security.speaker_high_threshold must be >= security.speaker_threshold.")
    if cfg.security.max_failed_verifications < 1:
        raise ValueError("security.max_failed_verifications must be >= 1.")
    if any(sec <= 0 for sec in cfg.security.lockout_cooldown_seconds):
        raise ValueError("security.lockout_cooldown_seconds entries must be positive.")
    if cfg.security.enrollment_phrases_count < 1:
        raise ValueError("security.enrollment_phrases_count must be >= 1.")
    if not 0.0 < cfg.security.min_enroll_peak < 1.0:
        raise ValueError("security.min_enroll_peak must be in (0.0, 1.0).")
    if not cfg.security.min_enroll_peak < cfg.security.max_enroll_clip_peak <= 1.0:
        raise ValueError("security.max_enroll_clip_peak must be in (min_enroll_peak, 1.0].")
    if cfg.security.min_enroll_seconds <= 0.0:
        raise ValueError("security.min_enroll_seconds must be positive.")
    if cfg.media.resolver_provider not in {"yt_dlp", "youtube_api"}:
        raise ValueError("media.resolver_provider must be 'yt_dlp' or 'youtube_api'.")
    if cfg.media.resolver_timeout_seconds <= 0.0:
        raise ValueError("media.resolver_timeout_seconds must be positive.")
    if cfg.media.resolver_cache_ttl_seconds < 1:
        raise ValueError("media.resolver_cache_ttl_seconds must be >= 1.")
    if cfg.media.resolver_max_results < 1:
        raise ValueError("media.resolver_max_results must be >= 1.")
    if cfg.media.media_session_ttl_seconds < 1:
        raise ValueError("media.media_session_ttl_seconds must be >= 1.")
    if cfg.media.window_track_timeout_seconds <= 0.0:
        raise ValueError("media.window_track_timeout_seconds must be positive.")
    if cfg.media.window_close_wait_seconds <= 0.0:
        raise ValueError("media.window_close_wait_seconds must be positive.")
    if cfg.media.clarification_ttl_seconds <= 0.0:
        raise ValueError("media.clarification_ttl_seconds must be positive.")


def load_config(config_path: Path) -> AppConfig:
    """Load, parse, and validate Swiby configuration from a YAML file."""
    resolved = config_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Root of settings.yaml must be a mapping.")

    # Resolve relative asset paths from the repository root (parent of config/).
    project_root = resolved.parent.parent

    audio_raw = _require_section(raw, "audio")
    hotkey_raw = _require_section(raw, "hotkey")
    wake_raw = raw.get("wake") or {}
    if not isinstance(wake_raw, dict):
        raise ValueError("Invalid config section: 'wake'")
    vad_raw = _require_section(raw, "vad")
    stt_raw = _require_section(raw, "stt")
    tts_raw = _require_section(raw, "tts")
    security_raw = _require_section(raw, "security")
    debug_raw = raw.get("debug") or {}
    if not isinstance(debug_raw, dict):
        raise ValueError("Invalid config section: 'debug'")
    nlu_raw = raw.get("nlu") or {}
    if not isinstance(nlu_raw, dict):
        raise ValueError("Invalid config section: 'nlu'")
    kb_raw = raw.get("kb") or {}
    if not isinstance(kb_raw, dict):
        raise ValueError("Invalid config section: 'kb'")
    system_raw = raw.get("system") or {}
    if not isinstance(system_raw, dict):
        raise ValueError("Invalid config section: 'system'")
    productivity_raw = raw.get("productivity") or {}
    if not isinstance(productivity_raw, dict):
        raise ValueError("Invalid config section: 'productivity'")
    orch_raw = raw.get("orchestrator") or {}
    if not isinstance(orch_raw, dict):
        raise ValueError("Invalid config section: 'orchestrator'")
    web_raw = raw.get("web") or {}
    if not isinstance(web_raw, dict):
        raise ValueError("Invalid config section: 'web'")
    knowledge_raw = raw.get("knowledge") or {}
    if not isinstance(knowledge_raw, dict):
        raise ValueError("Invalid config section: 'knowledge'")
    media_raw = raw.get("media") or {}
    if not isinstance(media_raw, dict):
        raise ValueError("Invalid config section: 'media'")

    cfg = AppConfig(
        audio=AudioConfig(
            sample_rate=int(audio_raw["sample_rate"]),
            channels=int(audio_raw["channels"]),
            dtype=str(audio_raw["dtype"]),
            block_size=int(audio_raw["block_size"]),
            input_device=audio_raw.get("input_device"),
            output_device=audio_raw.get("output_device"),
            max_record_seconds=float(audio_raw["max_record_seconds"]),
            auto_adapt_devices=bool(audio_raw.get("auto_adapt_devices", True)),
            device_check_interval_s=float(audio_raw.get("device_check_interval_s", 3.0)),
            normalize_target_peak=float(audio_raw.get("normalize_target_peak", 0.7)),
            normalize_max_gain=float(audio_raw.get("normalize_max_gain", 6.0)),
            pre_roll_seconds=float(audio_raw.get("pre_roll_seconds", 0.6)),
            ring_buffer_seconds=float(audio_raw.get("ring_buffer_seconds", 2.0)),
        ),
        hotkey=HotkeyConfig(
            push_to_talk=str(hotkey_raw["push_to_talk"]),
            hard_mute=(
                str(hotkey_raw["hard_mute"]).strip()
                if hotkey_raw.get("hard_mute")
                else None
            ),
        ),
        wake=WakeConfig(
            enabled=bool(wake_raw.get("enabled", True)),
            backend=str(
                wake_raw.get("backend", wake_raw.get("engine", "openwakeword"))
            ).lower(),
            model_path=str(wake_raw.get("model_path", "models/wake/swiby.onnx")),
            inference_framework=str(wake_raw.get("inference_framework", "onnx")),
            threshold=(
                float(wake_raw["threshold"])
                if wake_raw.get("threshold") is not None
                else max(0.0, min(1.0, 1.0 - float(wake_raw.get("sensitivity", 0.5))))
            ),
            sensitivity=float(wake_raw.get("sensitivity", 0.5)),
            cooldown_seconds=float(wake_raw.get("cooldown_seconds", 2.0)),
            pre_roll_seconds=float(wake_raw.get("pre_roll_seconds", 0.5)),
        ),
        vad=VadConfig(
            threshold=float(vad_raw["threshold"]),
            min_speech_ms=int(vad_raw["min_speech_ms"]),
            min_silence_ms=int(vad_raw["min_silence_ms"]),
            speech_pad_ms=int(vad_raw["speech_pad_ms"]),
            no_speech_timeout_s=float(vad_raw["no_speech_timeout_s"]),
            min_speech_peak=float(vad_raw.get("min_speech_peak", 0.015)),
        ),
        stt=SttConfig(
            model_size=str(stt_raw["model_size"]),
            device=str(stt_raw["device"]),
            compute_type=str(stt_raw["compute_type"]),
            language=stt_raw.get("language"),
            beam_size=int(stt_raw["beam_size"]),
            initial_prompt=(
                str(stt_raw["initial_prompt"]).strip()
                if stt_raw.get("initial_prompt")
                else None
            ),
            hotwords=(
                str(stt_raw["hotwords"]).strip()
                if stt_raw.get("hotwords")
                else None
            ),
            condition_on_previous_text=bool(
                stt_raw.get("condition_on_previous_text", False)
            ),
            no_speech_threshold=float(stt_raw.get("no_speech_threshold", 0.5)),
        ),
        tts=TtsConfig(
            engine=str(tts_raw["engine"]),
            fallback_engine=str(tts_raw["fallback_engine"]),
            piper_model_path=_resolve_path(project_root, str(tts_raw["piper_model_path"])),
            piper_config_path=_resolve_path(project_root, str(tts_raw["piper_config_path"])),
            pyttsx3_rate=int(tts_raw["pyttsx3_rate"]),
            pyttsx3_volume=float(tts_raw["pyttsx3_volume"]),
        ),
        security=SecurityConfig(
            delete_audio_after_stt=bool(security_raw["delete_audio_after_stt"]),
            speaker_verification_enabled=bool(
                security_raw.get("speaker_verification_enabled", False)
            ),
            speaker_threshold=float(security_raw.get("speaker_threshold", 0.22)),
            speaker_high_threshold=float(security_raw.get("speaker_high_threshold", 0.45)),
            max_failed_verifications=int(security_raw.get("max_failed_verifications", 4)),
            lockout_cooldown_seconds=tuple(
                int(sec)
                for sec in security_raw.get("lockout_cooldown_seconds", [30, 120, 600])
            ),
            lockout_password_username=str(
                security_raw.get("lockout_password_username", "lockout_password")
            ),
            pin_username=str(security_raw.get("pin_username", "high_risk_pin")),
            keyring_master_key_username=str(
                security_raw.get("keyring_master_key_username", "voiceprint_master_key")
            ),
            speaker_model_source=str(
                security_raw.get("speaker_model_source", "speechbrain/spkrec-ecapa-voxceleb")
            ),
            speaker_model_dir=_resolve_path(
                project_root,
                str(security_raw.get("speaker_model_dir", "models/speaker_ecapa")),
            ),
            speaker_device=str(security_raw.get("speaker_device", "cpu")),
            keyring_service=str(security_raw.get("keyring_service", "swiby.speaker_id")),
            keyring_username=str(security_raw.get("keyring_username", "owner_voiceprint")),
            enrollment_phrases_count=int(security_raw.get("enrollment_phrases_count", 20)),
            min_enroll_peak=float(security_raw.get("min_enroll_peak", 0.03)),
            max_enroll_clip_peak=float(security_raw.get("max_enroll_clip_peak", 0.99)),
            min_enroll_seconds=float(security_raw.get("min_enroll_seconds", 0.5)),
            audit_log_path=_resolve_path(
                project_root, str(security_raw.get("audit_log_path", "logs/audit.jsonl"))
            ),
        ),
        debug=DebugConfig(
            save_last_wav=bool(debug_raw.get("save_last_wav", False)),
            last_wav_path=_resolve_path(
                project_root, str(debug_raw.get("last_wav_path", "debug/last.wav"))
            ),
        ),
        nlu=NluConfig(
            vocabulary_path=_resolve_path(
                project_root, str(nlu_raw.get("vocabulary_path", "config/vocabulary.yaml"))
            ),
            intents_path=_resolve_path(
                project_root, str(nlu_raw.get("intents_path", "config/intents.yaml"))
            ),
            wake_word_threshold=float(nlu_raw.get("wake_word_threshold", 78.0)),
            fuzzy_threshold=float(nlu_raw.get("fuzzy_threshold", 82.0)),
            metaphone_min_score=float(nlu_raw.get("metaphone_min_score", 60.0)),
            metaphone_bonus=float(nlu_raw.get("metaphone_bonus", 15.0)),
            min_token_length=int(nlu_raw.get("min_token_length", 3)),
            rapidfuzz_threshold=float(nlu_raw.get("rapidfuzz_threshold", 0.82)),
            semantic_threshold=float(nlu_raw.get("semantic_threshold", 0.62)),
            low_confidence_threshold=float(nlu_raw.get("low_confidence_threshold", 0.40)),
            minilm_model_name=str(
                nlu_raw.get("minilm_model_name", "sentence-transformers/all-MiniLM-L6-v2")
            ),
            minilm_cache_dir=_resolve_path(
                project_root, str(nlu_raw.get("minilm_cache_dir", "models/minilm"))
            ),
            exit_phrases=tuple(
                str(p).strip().lower()
                for p in nlu_raw.get("exit_phrases", ["bye", "bye bye", "bye-bye", "goodbye"])
                if str(p).strip()
            ),
            speak_on_exit=bool(nlu_raw.get("speak_on_exit", False)),
            followup_window_seconds=float(nlu_raw.get("followup_window_seconds", 8.0)),
            filler_words=tuple(
                str(w).strip().lower()
                for w in nlu_raw.get(
                    "filler_words",
                    [
                        "all set",
                        "and then",
                        "can you",
                        "could you",
                        "would you",
                        "then",
                        "now",
                        "okay",
                        "ok",
                        "so",
                        "hey",
                        "hi",
                        "hello",
                        "please",
                        "um",
                        "uh",
                        "kindly",
                    ],
                )
                if str(w).strip()
            ),
        ),
        kb=KbConfig(
            db_path=_resolve_path(project_root, str(kb_raw.get("db_path", "data/swiby.db"))),
            encrypted=bool(kb_raw.get("encrypted", False)),
            keyring_service=str(kb_raw.get("keyring_service", "swiby.kb")),
            keyring_key_username=str(kb_raw.get("keyring_key_username", "kb_sqlcipher_key")),
            minilm_model_name=str(
                kb_raw.get(
                    "minilm_model_name",
                    nlu_raw.get("minilm_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                )
            ),
            minilm_cache_dir=_resolve_path(
                project_root,
                str(kb_raw.get("minilm_cache_dir", nlu_raw.get("minilm_cache_dir", "models/minilm"))),
            ),
            embedding_dim=max(1, int(kb_raw.get("embedding_dim", 384))),
            fts_weight=float(kb_raw.get("fts_weight", 0.45)),
            vector_weight=float(kb_raw.get("vector_weight", 0.55)),
        ),
        system=SystemAgentConfig(
            allowlist_path=_resolve_path(
                project_root, str(system_raw.get("allowlist_path", "config/allowlist.yaml"))
            ),
            default_volume_step=int(system_raw.get("default_volume_step", 10)),
            default_brightness_step=int(system_raw.get("default_brightness_step", 10)),
        ),
        productivity=ProductivityConfig(
            default_timer_minutes=int(productivity_raw.get("default_timer_minutes", 5)),
        ),
        orchestrator=OrchestratorConfig(
            routines_path=_resolve_path(
                project_root, str(orch_raw.get("routines_path", "config/routines.yaml"))
            ),
            max_context_turns=max(1, int(orch_raw.get("max_context_turns", 10))),
            max_undo_entries=max(1, int(orch_raw.get("max_undo_entries", 10))),
            retry_on_verify_failure=bool(orch_raw.get("retry_on_verify_failure", True)),
        ),
        web=WebAgentConfig(
            allowlist_path=_resolve_path(
                project_root, str(web_raw.get("allowlist_path", "config/allowlist.yaml"))
            ),
            rss_feeds_path=_resolve_path(
                project_root, str(web_raw.get("rss_feeds_path", "config/rss_feeds.yaml"))
            ),
            timeout_seconds=max(1.0, float(web_raw.get("timeout_seconds", 10.0))),
            user_agent=str(
                web_raw.get("user_agent", "Swiby-OfflineAssistant/1.0 (+local-owner)")
            ),
            default_city=str(web_raw.get("default_city") or "").strip(),
            default_currency=str(web_raw.get("default_currency") or "").strip().upper(),
            weather_ttl_seconds=max(1, int(web_raw.get("weather_ttl_seconds", 3600))),
            news_ttl_seconds=max(1, int(web_raw.get("news_ttl_seconds", 1800))),
            wikipedia_ttl_seconds=max(1, int(web_raw.get("wikipedia_ttl_seconds", 604800))),
            currency_ttl_seconds=max(1, int(web_raw.get("currency_ttl_seconds", 21600))),
            search_ttl_seconds=max(1, int(web_raw.get("search_ttl_seconds", 1800))),
        ),
        knowledge=KnowledgeConfig(
            allowlist_path=_resolve_path(
                project_root, str(knowledge_raw.get("allowlist_path", "config/allowlist.yaml"))
            ),
            allowed_extensions=tuple(
                str(ext).strip().lower()
                for ext in knowledge_raw.get("allowed_extensions", [".pdf", ".docx", ".txt", ".md"])
                if str(ext).strip()
            ),
            chunk_size_chars=max(100, int(knowledge_raw.get("chunk_size_chars", 600))),
            chunk_overlap_chars=max(0, int(knowledge_raw.get("chunk_overlap_chars", 100))),
            max_file_size_mb=max(0.1, float(knowledge_raw.get("max_file_size_mb", 10.0))),
            max_search_results=max(1, int(knowledge_raw.get("max_search_results", 5))),
        ),
        media=MediaAgentConfig(
            allowlist_path=_resolve_path(
                project_root, str(media_raw.get("allowlist_path", "config/allowlist.yaml"))
            ),
            default_volume_step=int(
                media_raw.get("default_volume_step", system_raw.get("default_volume_step", 10))
            ),
            verify_attempts=max(1, int(media_raw.get("verify_attempts", 12))),
            verify_sleep_s=max(0.05, float(media_raw.get("verify_sleep_s", 0.25))),
            resolver_provider=str(media_raw.get("resolver_provider", "yt_dlp")).strip().lower(),
            resolver_timeout_seconds=float(media_raw.get("resolver_timeout_seconds", 10.0)),
            resolver_cache_ttl_seconds=int(media_raw.get("resolver_cache_ttl_seconds", 1800)),
            resolver_max_results=int(media_raw.get("resolver_max_results", 5)),
            media_session_ttl_seconds=int(media_raw.get("media_session_ttl_seconds", 600)),
            replace_previous_window=bool(media_raw.get("replace_previous_window", True)),
            single_playback=bool(media_raw.get("single_playback", True)),
            close_untracked_matches=bool(media_raw.get("close_untracked_matches", True)),
            window_track_timeout_seconds=float(
                media_raw.get("window_track_timeout_seconds", 5.0)
            ),
            window_close_wait_seconds=float(
                media_raw.get("window_close_wait_seconds", 2.0)
            ),
            clarification_ttl_seconds=float(
                media_raw.get("clarification_ttl_seconds", 30.0)
            ),
            youtube_api_enabled=bool(media_raw.get("youtube_api_enabled", False)),
            youtube_api_keyring_service=str(
                media_raw.get("youtube_api_keyring_service", "swiby.media")
            ),
            youtube_api_keyring_username=str(
                media_raw.get("youtube_api_keyring_username", "youtube_data_api_key")
            ),
        ),
    )
    _validate_config(cfg)
    return cfg
