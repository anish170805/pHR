"""Reusable SQLAlchemy engines built from DATABASE_URL / DATABASE_URL_UNPOOLED."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.exc import SQLAlchemyError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_DIR = PROJECT_ROOT / "data" / "database"
TABLES = ("employees", "user_credentials", "leave_balances", "leave_requests")

_POSTGRES_DRIVERS = {"postgres", "postgresql", "postgresql+psycopg", "postgres+psycopg"}


class DatabaseError(RuntimeError):
    """Database failure with a message that is safe to print."""


def describe_error(exc: BaseException) -> str:
    """Return a short description without URLs, parameters or row contents."""
    original = getattr(exc, "orig", exc)
    diag = getattr(original, "diag", None)
    message = getattr(diag, "message_primary", None)
    return f"{type(original).__name__}: {message}" if message else type(original).__name__


def normalize_database_url(raw_url: str, *, name: str = "DATABASE_URL") -> URL:
    """Accept postgres:// or postgresql:// URLs and use the psycopg 3 driver."""
    try:
        url = make_url(raw_url)
    except Exception as exc:  # parse errors can echo the URL, so do not chain
        raise DatabaseError(f"{name} is invalid ({type(exc).__name__}).") from None
    if url.drivername not in _POSTGRES_DRIVERS:
        raise DatabaseError(f"{name} must be a PostgreSQL URL (postgresql://...).")
    return url.set(drivername="postgresql+psycopg")


def _build_engine(url: URL) -> Engine:
    return create_engine(
        url,
        pool_size=5,
        max_overflow=5,
        pool_pre_ping=True,
        pool_recycle=1800,
        hide_parameters=True,
        connect_args={
            "connect_timeout": 10,
            # Neon's pooled endpoint (PgBouncer) can reject server-side prepared
            # statements created automatically by psycopg 3.
            "prepare_threshold": None,
        },
    )


def _load_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Pooled application engine (Neon pooler or local PostgreSQL)."""
    _load_env()
    raw_url = os.getenv("DATABASE_URL")
    if not raw_url:
        raise DatabaseError("DATABASE_URL is not set (see .env.example).")
    return _build_engine(normalize_database_url(raw_url))


@lru_cache(maxsize=1)
def get_direct_engine() -> Engine:
    """Unpooled engine for session-level advisory locks and schema migrations.

    Neon's -pooler endpoint uses transaction pooling, which cannot keep
    session-level state such as pg_advisory_lock. Use DATABASE_URL_UNPOOLED
    when configured, otherwise fall back to DATABASE_URL (local PostgreSQL).
    """
    _load_env()
    name = "DATABASE_URL_UNPOOLED"
    raw_url = os.getenv(name)
    if not raw_url:
        name = "DATABASE_URL"
        raw_url = os.getenv(name)
    if not raw_url:
        raise DatabaseError("DATABASE_URL is not set (see .env.example).")
    return _build_engine(normalize_database_url(raw_url, name=name))


def check_connection(engine: Engine) -> None:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise DatabaseError(
            f"Cannot connect to PostgreSQL ({describe_error(exc)}). "
            "Check the database URL, that the database exists, and that the server is reachable."
        ) from None
