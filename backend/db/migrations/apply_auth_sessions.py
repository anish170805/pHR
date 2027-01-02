"""Apply the additive auth_sessions migration to DATABASE_URL.

Run from the project root with the backend environment active:
    python backend/db/migrations/apply_auth_sessions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from db.connection import (  # noqa: E402
    DatabaseError, check_connection, describe_error, get_direct_engine,
)

MIGRATION_FILE = Path(__file__).with_name("001_auth_sessions.sql")
EXPECTED_COLUMNS = {"session_id", "employee_id", "created_at", "expires_at", "revoked_at"}


def main() -> int:
    try:
        engine = get_direct_engine()
        check_connection(engine)
        inspector = inspect(engine)
        tables = set(inspector.get_table_names(schema="public"))
        if "employees" not in tables:
            raise DatabaseError("Required table public.employees does not exist.")
        if "auth_sessions" in tables:
            columns = {column["name"] for column in inspector.get_columns("auth_sessions", schema="public")}
            if columns != EXPECTED_COLUMNS:
                raise DatabaseError(
                    "public.auth_sessions already exists with an unexpected column set; inspect it manually."
                )
            print("auth_sessions already exists with the expected columns; nothing changed.")
            return 0

        sql = MIGRATION_FILE.read_text(encoding="utf-8")
        raw = engine.raw_connection()
        try:
            raw.driver_connection.autocommit = True
            raw.driver_connection.execute(sql)
        except Exception as exc:
            raise DatabaseError(
                f"auth_sessions migration failed ({describe_error(exc)})."
            ) from None
        finally:
            raw.invalidate()

        print("auth_sessions migration applied.")
        return 0
    except (DatabaseError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
