"""Voice settings defaults and env overrides."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.voice import settings as voice_settings  # noqa: E402


def test_worker_filler_delay_defaults_to_point_six(monkeypatch) -> None:
    monkeypatch.setattr(voice_settings, "load_env", lambda: None)
    monkeypatch.setenv(
        "INTERNAL_SERVICE_TOKEN", "x" * 32
    )
    monkeypatch.delenv("VOICE_FILLER_DELAY_SECONDS", raising=False)
    voice_settings.get_worker_settings.cache_clear()
    try:
        assert voice_settings.get_worker_settings().filler_delay_seconds == 0.6
    finally:
        voice_settings.get_worker_settings.cache_clear()


def test_worker_filler_delay_env_override(monkeypatch) -> None:
    monkeypatch.setattr(voice_settings, "load_env", lambda: None)
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "x" * 32)
    monkeypatch.setenv("VOICE_FILLER_DELAY_SECONDS", "0.9")
    voice_settings.get_worker_settings.cache_clear()
    try:
        assert voice_settings.get_worker_settings().filler_delay_seconds == 0.9
    finally:
        voice_settings.get_worker_settings.cache_clear()
