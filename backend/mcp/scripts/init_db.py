"""Create the pHR tables from data/database/schema.sql.

Usage (project root): python scripts/init_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sqlalchemy import inspect
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from db.connection import (
    DATABASE_DIR, TABLES, DatabaseError, check_connection, describe_error,
    get_direct_engine,
)


def init_schema(engine: Engine) -> bool:
    """Apply schema.sql to an empty database. Returns False if already applied."""
    existing = set(inspect(engine).get_table_names()) & set(TABLES)
    if existing == set(TABLES):
        return False
    if existing:
        raise DatabaseError(
            f"Partial schema found ({', '.join(sorted(existing))}). Nothing changed; "
            "use an empty database."
        )
    sql = (DATABASE_DIR / "schema.sql").read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        # The psycopg connection runs the whole multi-statement script; it stops
        # at the first error. schema.sql carries its own BEGIN/COMMIT.
        raw.driver_connection.autocommit = True
        raw.driver_connection.execute(sql)
    except Exception as exc:
        raise DatabaseError(f"schema.sql failed ({describe_error(exc)}).") from None
    finally:
        raw.invalidate()  # discard: autocommit changed and a transaction may be open
    return True


def main() -> int:
    try:
        engine = get_direct_engine()
        check_connection(engine)
        created = init_schema(engine)
    except (DatabaseError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1
    print("Schema created." if created else "All tables already exist. Nothing changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
