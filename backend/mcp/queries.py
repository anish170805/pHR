"""Read-only, parameterized queries run as the phr_mcp_ro role.

Do NOT add __init__.py to this folder: it would shadow the installed `mcp` SDK.
"""

import os
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

_POSTGRES_DRIVERS = {"postgres", "postgresql", "postgresql+psycopg", "postgres+psycopg"}


@lru_cache(maxsize=1)
def get_engine():
    raw_url = os.getenv("MCP_DATABASE_URL")
    if not raw_url:
        raise RuntimeError("MCP_DATABASE_URL is not set")
    url = make_url(raw_url)
    if url.drivername not in _POSTGRES_DRIVERS:
        raise RuntimeError("MCP_DATABASE_URL must be a PostgreSQL URL")
    url = url.set(drivername="postgresql+psycopg")
    return create_engine(
        url, pool_pre_ping=True, pool_recycle=1800, hide_parameters=True,
        connect_args={"connect_timeout": 10, "prepare_threshold": None},
    )


def _set(conn, key: str, value: str) -> None:
    # transaction-local setting, used by row-level security
    conn.execute(text("SELECT set_config(:k, :v, true)"), {"k": key, "v": value})


def _clean(row) -> dict:
    out = {}
    for key, value in row.items():
        if isinstance(value, Decimal):
            value = float(value)
        elif isinstance(value, (date, datetime)):
            value = value.isoformat()
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            value = str(value)
        out[key] = value
    return out


@contextmanager
def session(employee_id: str):
    """Yield (connection, caller row or None). Role comes from the DB, not the client."""
    with get_engine().begin() as conn:
        _set(conn, "app.employee_id", employee_id)
        row = conn.execute(
            text(
                "SELECT employee_id, full_name, department, job_title, manager_id, "
                "access_role FROM employees WHERE employee_id = :id"
            ),
            {"id": employee_id},
        ).mappings().first()
        if row:
            _set(conn, "app.role", row["access_role"])
            _set(conn, "app.manager_id", row["manager_id"] or "")
        yield conn, (dict(row) if row else None)


def employee_name(conn, employee_id: str | None) -> str | None:
    return conn.execute(
        text("SELECT full_name FROM employees WHERE employee_id = :id"),
        {"id": employee_id},
    ).scalar()


def leave_balances(conn, employee_id: str, leave_type: str | None, year: int) -> list[dict]:
    rows = conn.execute(
        text(
            "SELECT leave_type, total_days AS total, used_days AS used, "
            "pending_days AS pending, total_days - used_days - pending_days AS remaining "
            "FROM leave_balances WHERE employee_id = :id AND leave_year = :year "
            "AND (CAST(:type AS text) IS NULL OR leave_type = :type) ORDER BY leave_type"
        ),
        {"id": employee_id, "year": year, "type": leave_type},
    ).mappings()
    return [_clean(r) for r in rows]


REQUEST_COLUMNS = (
    "request_id, leave_type, start_date, end_date, days_requested, status, submitted_at"
)


def leave_history(conn, employee_id: str, limit: int) -> list[dict]:
    rows = conn.execute(
        text(
            f"SELECT {REQUEST_COLUMNS} FROM leave_requests WHERE employee_id = :id "
            "ORDER BY start_date DESC LIMIT :limit"
        ),
        {"id": employee_id, "limit": limit},
    ).mappings()
    return [_clean(r) for r in rows]


def leave_request(conn, employee_id: str, request_id: str) -> dict | None:
    row = conn.execute(
        text(
            f"SELECT {REQUEST_COLUMNS} FROM leave_requests "
            "WHERE request_id = CAST(:rid AS uuid) AND employee_id = :id"
        ),
        {"rid": request_id, "id": employee_id},
    ).mappings().first()
    return _clean(row) if row else None
