"""Voice settings. Backend and worker load separate subsets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required.")
    return value


def _text(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or default


def _number(name: str, default: float) -> float:
    value = float(_text(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _internal_token() -> str:
    token = _required("INTERNAL_SERVICE_TOKEN")
    if len(token.encode()) < 32:
        raise ValueError("INTERNAL_SERVICE_TOKEN must contain at least 32 bytes.")
    return token


@dataclass(frozen=True)
class BackendVoiceSettings:
    livekit_url: str
    api_key: str
    api_secret: str
    agent_name: str
    token_ttl_seconds: int
    session_ttl_seconds: int
    internal_token: str
    create_per_minute: int
    max_concurrent_runs: int
    request_timeout_seconds: float


@dataclass(frozen=True)
class WorkerSettings:
    agent_name: str
    backend_url: str
    internal_token: str
    stt_model: str
    stt_language: str
    tts_model: str
    tts_voice: str
    filler_delay_seconds: float
    request_timeout_seconds: float


@lru_cache(maxsize=1)
def get_backend_voice_settings() -> BackendVoiceSettings:
    load_env()
    return BackendVoiceSettings(
        livekit_url=_required("LIVEKIT_URL"),
        api_key=_required("LIVEKIT_API_KEY"),
        api_secret=_required("LIVEKIT_API_SECRET"),
        agent_name=_text("LIVEKIT_AGENT_NAME", "phr-voice"),
        token_ttl_seconds=int(_number("LIVEKIT_TOKEN_TTL_SECONDS", 600)),
        session_ttl_seconds=int(_number("VOICE_SESSION_TTL_SECONDS", 1800)),
        internal_token=_internal_token(),
        create_per_minute=int(_number("RATE_LIMIT_VOICE_SESSION_PER_MIN", 10)),
        max_concurrent_runs=int(_number("MAX_CONCURRENT_AGENT_RUNS_PER_USER", 2)),
        request_timeout_seconds=_number("REQUEST_TIMEOUT_SECONDS", 60),
    )


@lru_cache(maxsize=1)
def get_worker_settings() -> WorkerSettings:
    load_env()
    return WorkerSettings(
        agent_name=_text("LIVEKIT_AGENT_NAME", "phr-voice"),
        backend_url=_text("BACKEND_URL", "http://localhost:8000").rstrip("/"),
        internal_token=_internal_token(),
        stt_model=_text("STT_MODEL", "deepgram/nova-3"),
        stt_language=_text("STT_LANGUAGE", "en"),
        tts_model=_text("TTS_MODEL", "cartesia/sonic-3"),
        tts_voice=_text("TTS_VOICE", "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
        filler_delay_seconds=_number("VOICE_FILLER_DELAY_SECONDS", 1.2),
        request_timeout_seconds=_number("REQUEST_TIMEOUT_SECONDS", 60),
    )
