"""Apply the additive user_credentials.created_at migration.

Run from the project root with the backend environment active:
    python backend/db/migrations/apply_user_credentials_created_at.py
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

MIGRATION_FILE = Path(__file__).with_name("002_user_credentials_created_at.sql")


def _created_at_is_valid(engine) -> bool:
    columns = {
        column["name"]: column
        for column in inspect(engine).get_columns("user_credentials", schema="public")
    }
    column = columns.get("created_at")
    data_type = str(column["type"]).upper() if column else ""
    return bool(
        column
        and not column["nullable"]
        and "TIMESTAMP" in data_type
        and "WITH TIME ZONE" not in data_type
        and column.get("default")
    )


def main() -> int:
    try:
        engine = get_direct_engine()
        check_connection(engine)
        tables = set(inspect(engine).get_table_names(schema="public"))
        if "user_credentials" not in tables:
            raise DatabaseError("Required table public.user_credentials does not exist.")
        names = {
            column["name"]
            for column in inspect(engine).get_columns("user_credentials", schema="public")
        }
        if "created_at" in names:
            if not _created_at_is_valid(engine):
                raise DatabaseError(
                    "public.user_credentials.created_at exists with an unexpected definition."
                )
            print("user_credentials.created_at already exists; nothing changed.")
            return 0

        raw = engine.raw_connection()
        try:
            raw.driver_connection.autocommit = True
            raw.driver_connection.execute(MIGRATION_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DatabaseError(
                f"created_at migration failed ({describe_error(exc)})."
            ) from None
        finally:
            raw.invalidate()

        if not _created_at_is_valid(engine):
            raise DatabaseError("Migration completed but created_at verification failed.")
        print("user_credentials.created_at migration applied and verified.")
        return 0
    except (DatabaseError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
