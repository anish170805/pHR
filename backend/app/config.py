"""Environment-backed settings for the FastAPI application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    jwt_algorithm: str
    jwt_expire_minutes: int
    jwt_issuer: str
    jwt_audience: str
    csrf_secret: str
    frontend_origin: str
    cookie_secure: bool
    cookie_samesite: str
    auth_cookie_name: str
    csrf_cookie_name: str
    login_max_failed_attempts: int
    login_tracking_window_minutes: int
    login_lockout_minutes: int
    login_rate_limit_per_minute: int

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        jwt_secret = os.getenv("JWT_SECRET", "").strip()
        csrf_secret = os.getenv("CSRF_SECRET", "").strip()
        if len(jwt_secret.encode("utf-8")) < 32:
            raise ValueError("JWT_SECRET must contain at least 32 bytes.")
        if len(csrf_secret.encode("utf-8")) < 32:
            raise ValueError("CSRF_SECRET must contain at least 32 bytes.")

        algorithm = os.getenv("JWT_ALGORITHM", "HS256").strip()
        if algorithm != "HS256":
            raise ValueError("JWT_ALGORITHM must be HS256.")

        samesite = os.getenv("COOKIE_SAMESITE", "lax").strip().lower()
        if samesite not in {"lax", "strict", "none"}:
            raise ValueError("COOKIE_SAMESITE must be lax, strict, or none.")
        cookie_secure = _env_bool("COOKIE_SECURE", default=True)
        if samesite == "none" and not cookie_secure:
            raise ValueError("SameSite=None cookies require COOKIE_SECURE=true.")

        return cls(
            jwt_secret=jwt_secret,
            jwt_algorithm=algorithm,
            jwt_expire_minutes=_positive_int("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", 30),
            jwt_issuer=os.getenv("JWT_ISSUER", "phr-api").strip(),
            jwt_audience=os.getenv("JWT_AUDIENCE", "phr-client").strip(),
            csrf_secret=csrf_secret,
            frontend_origin=os.getenv("FRONTEND_ORIGIN", "http://localhost:3000").rstrip("/"),
            cookie_secure=cookie_secure,
            cookie_samesite=samesite,
            auth_cookie_name=os.getenv("AUTH_COOKIE_NAME", "phr_access").strip(),
            csrf_cookie_name=os.getenv("CSRF_COOKIE_NAME", "phr_csrf").strip(),
            login_max_failed_attempts=_positive_int("LOGIN_MAX_FAILED_ATTEMPTS", 5),
            login_tracking_window_minutes=_positive_int("LOGIN_TRACKING_WINDOW_MINUTES", 15),
            login_lockout_minutes=_positive_int("LOGIN_LOCKOUT_MINUTES", 15),
            login_rate_limit_per_minute=_positive_int("RATE_LIMIT_LOGIN_PER_MIN", 5),
        )


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)).strip())
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return value


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
