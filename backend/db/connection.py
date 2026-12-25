"""Reusable SQLAlchemy engine built from DATABASE_URL."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_DIR = PROJECT_ROOT / "data" / "database"
TABLES = ("employees", "user_credentials", "leave_balances", "leave_requests")


class DatabaseError(RuntimeError):
    """Database failure with a message that is safe to print."""


def describe_error(exc: BaseException) -> str:
    """Return a short description without URLs, parameters or row contents."""
    original = getattr(exc, "orig", exc)
    diag = getattr(original, "diag", None)
    message = getattr(diag, "message_primary", None)
    return f"{type(original).__name__}: {message}" if message else type(original).__name__


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create the pooled engine once per process. Existing env vars win over .env."""
    load_dotenv(PROJECT_ROOT / ".env")
    raw_url = os.getenv("DATABASE_URL")
    if not raw_url:
        raise DatabaseError("DATABASE_URL is not set (see .env.example).")
    try:
        url = make_url(raw_url)
        if url.drivername != "postgresql+psycopg":
            raise DatabaseError("DATABASE_URL must start with postgresql+psycopg://")
        return create_engine(
            url,
            pool_size=5,
            max_overflow=5,
            pool_pre_ping=True,
            pool_recycle=1800,
            hide_parameters=True,
            connect_args={"connect_timeout": 10},
        )
    except DatabaseError:
        raise
    except Exception as exc:  # parse errors can echo the URL, so do not chain
        raise DatabaseError(f"DATABASE_URL is invalid ({type(exc).__name__}).") from None


def check_connection(engine: Engine) -> None:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise DatabaseError(
            f"Cannot connect to PostgreSQL ({describe_error(exc)}). "
            "Check that the server runs, the database exists and DATABASE_URL is right."
        ) from None
