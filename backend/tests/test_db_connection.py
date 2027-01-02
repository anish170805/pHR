"""Database URL normalization tests (no network access)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from db.connection import DatabaseError, normalize_database_url  # noqa: E402


def test_neon_url_uses_psycopg_driver_and_keeps_query_params() -> None:
    url = normalize_database_url(
        "postgresql://user:p%40ss@ep-demo-pooler.region.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require"
    )
    assert url.drivername == "postgresql+psycopg"
    assert url.host == "ep-demo-pooler.region.aws.neon.tech"
    assert url.database == "neondb"
    assert url.password == "p@ss"
    assert dict(url.query) == {
        "sslmode": "require",
        "channel_binding": "require",
    }


@pytest.mark.parametrize(
    "raw",
    [
        "postgres://user:pass@localhost:5432/phr_db",
        "postgresql+psycopg://user:pass@localhost:5432/phr_db",
    ],
)
def test_postgres_schemes_are_accepted(raw: str) -> None:
    assert normalize_database_url(raw).drivername == "postgresql+psycopg"


def test_non_postgres_url_is_rejected() -> None:
    with pytest.raises(DatabaseError, match="PostgreSQL"):
        normalize_database_url("mysql://user:pass@localhost/phr_db")


def test_malformed_url_is_rejected_without_echoing_it() -> None:
    with pytest.raises(DatabaseError) as exc_info:
        normalize_database_url("postgresql://user:secret@host:notaport/db")
    assert "secret" not in str(exc_info.value)
