"""Seed pHR from data/database/seed_data.json. Safe to run repeatedly.

Conflict rule: a row whose key already exists is left untouched (DO NOTHING).
Any other violation (e.g. duplicate email) rolls back the whole run.

Usage (project root): python scripts/seed_db.py
Needs SEED_USER_PASSWORD (12+ characters) while accounts are still missing.
"""

import hashlib
import json
import os
import sys
import uuid
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from argon2 import PasswordHasher, Type
from sqlalchemy import MetaData, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError

from db.connection import (
    DATABASE_DIR, TABLES, DatabaseError, check_connection, describe_error, get_engine,
)

SEED_FILE = DATABASE_DIR / "seed_data.json"
PLACEHOLDER = "PLACEHOLDER_REPLACE_AT_SEED"
COLUMNS: dict[str, list[str]] = {
    "employees": ["employee_id", "full_name", "email", "department", "job_title",
                  "manager_id", "access_role"],
    "user_credentials": ["employee_id", "password_hash", "is_active"],
    "leave_balances": ["employee_id", "leave_type", "leave_year", "total_days",
                       "used_days", "pending_days"],
    "leave_requests": ["request_no", "employee_id", "leave_type", "start_date", "end_date",
                       "days_requested", "status", "submitted_at"],
}
CONFLICT_KEYS: dict[str, list[str]] = {
    "employees": ["employee_id"],
    "user_credentials": ["employee_id"],
    "leave_balances": ["employee_id", "leave_type", "leave_year"],
    "leave_requests": ["request_id"],
}
Rows = list[dict[str, Any]]


def load_seed(path: Path = SEED_FILE) -> dict[str, Rows]:
    """Read, validate and type the seed file."""
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(data, dict) or set(data) != set(TABLES):
        raise ValueError(f"top-level keys must be exactly: {', '.join(TABLES)}")
    seed: dict[str, Rows] = {}
    for table in TABLES:
        block = data[table]
        if not isinstance(block, dict) or block.get("columns") != COLUMNS[table]:
            raise ValueError(f"{table}: unexpected columns")
        rows = block.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{table}: rows must be a non-empty list")
        if any(not isinstance(r, list) or len(r) != len(COLUMNS[table]) for r in rows):
            raise ValueError(f"{table}: a row has the wrong number of values")
        seed[table] = [dict(zip(COLUMNS[table], r)) for r in rows]

    for row in seed["leave_balances"]:
        key = f"{row['employee_id']}{row['leave_type']}{row['leave_year']}"
        row["id"] = uuid.UUID(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest())
    for row in seed["leave_requests"]:
        row["request_id"] = uuid.UUID(f"c0000000-0000-4000-8000-{row.pop('request_no'):012d}")
        row["start_date"] = date.fromisoformat(row["start_date"])
        row["end_date"] = date.fromisoformat(row["end_date"])
        row["submitted_at"] = datetime.fromisoformat(row["submitted_at"])

    for table, keys in CONFLICT_KEYS.items():
        values = [tuple(r[k] for k in keys) for r in seed[table]]
        if len(values) != len(set(values)):
            raise ValueError(f"{table}: duplicate keys")
    ids = {r["employee_id"] for r in seed["employees"]}
    for table in TABLES[1:]:
        if any(r["employee_id"] not in ids for r in seed[table]):
            raise ValueError(f"{table}: unknown employee_id")
    if any(r["manager_id"] not in ids | {None} for r in seed["employees"]):
        raise ValueError("employees: unknown manager_id")
    if any(r["password_hash"] != PLACEHOLDER and not r["password_hash"].startswith("$argon2id$")
           for r in seed["user_credentials"]):
        raise ValueError("user_credentials: password_hash must be a placeholder or Argon2id")
    return seed


def _hash_missing(conn: Connection, table: Any, rows: Rows) -> Rows:
    """Hash passwords only for accounts that do not exist yet."""
    existing = set(conn.scalars(select(table.c.employee_id)))
    missing = [dict(r) for r in rows if r["employee_id"] not in existing]
    if not any(r["password_hash"] == PLACEHOLDER for r in missing):
        return missing
    if os.getenv("APP_ENV", "development").lower() == "production":
        raise DatabaseError("Refusing to seed test accounts with APP_ENV=production.")
    password = os.getenv("SEED_USER_PASSWORD", "")
    if len(password) < 12:
        raise DatabaseError("Set SEED_USER_PASSWORD (12+ characters) for the test accounts.")
    hasher = PasswordHasher(type=Type.ID)
    for row in missing:
        if row["password_hash"] == PLACEHOLDER:
            row["password_hash"] = hasher.hash(password)
    return missing


def seed_rows(conn: Connection, seed: dict[str, Rows]) -> dict[str, int]:
    """Insert missing rows in FK order inside the caller's transaction."""
    metadata = MetaData()
    metadata.reflect(conn, only=list(TABLES))
    inserted: dict[str, int] = {}
    for name in TABLES:
        table = metadata.tables[name]
        rows = seed[name]
        if name == "user_credentials":
            rows = _hash_missing(conn, table, rows)
        count = 0
        if rows:
            statement = (
                insert(table)
                .on_conflict_do_nothing(index_elements=CONFLICT_KEYS[name])
                .returning(table.c.employee_id)
            )
            count = len(conn.execute(statement, rows).all())
        inserted[name] = count
    return inserted


def main() -> int:
    try:
        engine = get_engine()  # also loads .env
        check_connection(engine)
        seed = load_seed()
        print("Seed file valid.")
        with engine.begin() as conn:  # commits on success, rolls back on any error
            inserted = seed_rows(conn, seed)
    except (DatabaseError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"ERROR: rolled back ({describe_error(exc)}).", file=sys.stderr)
        return 1
    for name, count in inserted.items():
        print(f"{name}: {count} inserted, {len(seed[name]) - count} already present")
    print("Seeding complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
