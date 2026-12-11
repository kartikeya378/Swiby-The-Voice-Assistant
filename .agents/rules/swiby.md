---
trigger: always_on
description: Swiby project rules covering stack, architecture, agent interface, hard security rules, and working style.
---

# Swiby project rules

Swiby is a fully offline, voice-controlled assistant for Windows 11, operated
ONLY by its owner. No paid AI APIs, ever. Only free no-key public APIs for
web data (Open-Meteo, Wikipedia, DuckDuckGo, RSS, frankfurter.app).

## Stack
Python 3.11, venv in `.venv`, CPU-only PyTorch.
- Audio: `sounddevice`
- Wake word: `openWakeWord` ("swiby" custom model later; placeholder until then)
- VAD: Silero VAD
- Speaker verification: SpeechBrain ECAPA-TDNN (cosine similarity)
- STT: `faster-whisper` (base, int8, CPU)
- TTS: Piper (fallback `pyttsx3`)
- NLU: rules + RapidFuzz + sentence-transformers MiniLM
- KB: SQLite + FTS5 + `sqlite-vec`; encrypt later with SQLCipher
- Scheduler: APScheduler; Tray UI: `pystray`

## Architecture
`mic -> wake word -> VAD -> speaker verify -> STT -> intent router -> orchestrator (permission gate) -> agent -> TTS`. Every step goes to the audit log.

Folders: `core/` `nlu/` `orchestrator/` `agents/` `kb/` `security/` `plugins/` `config/` `tests/`

## Agent interface (all agents follow it)
`class Agent`: `name`, `intents`, `risk_level` (`"low"|"medium"|"high"`),
`can_handle(intent)`, `run(params, context) -> Result`

Agents: `system`, `web`, `productivity`, `media`, `knowledge`, `security`.
(No `dev` agent for now.)

## Hard security rules
1. NEVER pass transcribed text to `os.system`, `subprocess`, `eval` or `exec`.
   Map intents to pre-written functions and an allowlist in `config/`.
2. Speaker verification runs on EVERY command, not just the first.
3. Risk tiers: `low` = voice match; `medium` = high voice score;
   `high` = voice + spoken confirmation + keyboard PIN or challenge phrase.
4. No listening network ports. Web agent may only call domains in `config`.
5. Secrets and voiceprint go in the OS keyring, never in plain files or git.
6. Do not store raw audio; delete it after transcription (except when an explicit opt-in debug flag in `config/settings.yaml` is enabled for local mic troubleshooting).
7. Append-only audit log: timestamp, score, intent, result.
8. Failed verification N times -> lockout until keyboard password.

## Working style
- Small, typed, commented Python. Config in YAML, no hardcoded paths/thresholds.
- Each phase must run and have tests before moving on.
- Explain any new dependency before adding it. Pin versions in `requirements.txt`.
- Ask before running terminal commands that modify the system.
