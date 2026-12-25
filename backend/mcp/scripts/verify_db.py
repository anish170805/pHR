"""Verify the pHR database. Changes nothing (the re-seed test is rolled back).

Usage (project root): python scripts/verify_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError

from db.connection import (
    TABLES, DatabaseError, check_connection, describe_error, get_engine,
)
from seed_db import load_seed, seed_rows

ORPHANS = """
SELECT (SELECT count(*) FROM employees e WHERE e.manager_id IS NOT NULL AND NOT EXISTS
          (SELECT 1 FROM employees m WHERE m.employee_id = e.manager_id))
     + (SELECT count(*) FROM user_credentials c LEFT JOIN employees e USING (employee_id)
          WHERE e.employee_id IS NULL)
     + (SELECT count(*) FROM leave_balances b LEFT JOIN employees e USING (employee_id)
          WHERE e.employee_id IS NULL)
     + (SELECT count(*) FROM leave_requests r LEFT JOIN employees e USING (employee_id)
          WHERE e.employee_id IS NULL)
"""

# Balances that disagree with requests, and requests that have no balance row.
MISMATCHES = """
WITH r AS (
  SELECT employee_id, leave_type, EXTRACT(YEAR FROM start_date)::int AS leave_year,
         COALESCE(SUM(days_requested) FILTER (WHERE status = 'approved'), 0) AS used,
         COALESCE(SUM(days_requested) FILTER (WHERE status = 'pending'), 0) AS pending
  FROM leave_requests GROUP BY 1, 2, 3
)
SELECT employee_id, leave_type, leave_year
FROM leave_balances b FULL JOIN r USING (employee_id, leave_type, leave_year)
WHERE (CAST(:emp AS text) IS NULL OR employee_id = :emp)
  AND (b.id IS NULL
       OR b.used_days <> COALESCE(r.used, 0)
       OR b.pending_days <> COALESCE(r.pending, 0)
       OR b.total_days - b.used_days - b.pending_days < 0)
"""


def counts(conn: Connection) -> dict[str, int]:
    # Table names come from the fixed TABLES tuple, never from input.
    return {t: conn.execute(text(f"SELECT count(*) FROM {t}")).scalar_one() for t in TABLES}


def main() -> int:
    failures = 0

    def check(ok: bool, label: str) -> None:
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")

    try:
        engine = get_engine()
        check_connection(engine)
        check(True, "connection")
        missing = set(TABLES) - set(inspect(engine).get_table_names())
        check(not missing, f"four tables exist {sorted(missing) or ''}".rstrip())
        if missing:
            return 1
        seed = load_seed()
        with engine.connect() as conn:
            actual = counts(conn)
            for table in TABLES:
                expected = len(seed[table])
                check(actual[table] == expected,
                      f"{table}: {actual[table]} rows (expected {expected})")
            check(conn.execute(text(ORPHANS)).scalar_one() == 0, "no orphan references")
            check(not conn.execute(text(MISMATCHES), {"emp": None}).all(),
                  "balances match leave requests")

            params = {"emp": "E102"}
            found = conn.execute(
                text("SELECT full_name FROM employees WHERE employee_id = :emp"), params
            ).scalar_one_or_none()
            check(found is not None, "E102 found")
            balances = conn.execute(text(
                "SELECT leave_type, total_days, used_days, pending_days, "
                "total_days - used_days - pending_days AS remaining "
                "FROM leave_balances WHERE employee_id = :emp ORDER BY leave_type"
            ), params).all()
            history = conn.execute(text(
                "SELECT count(*) FROM leave_requests WHERE employee_id = :emp"
            ), params).scalar_one()
            for b in balances:
                print(f"       E102 {b.leave_type}: total {b.total_days}, used {b.used_days}, "
                      f"pending {b.pending_days}, remaining {b.remaining}")
            check(len(balances) >= 3 and history > 0
                  and not conn.execute(text(MISMATCHES), params).all(),
                  f"E102 balances and history ({history} requests) consistent")

        with engine.connect() as conn:
            transaction = conn.begin()
            try:
                seed_rows(conn, seed)
                first = counts(conn)
                second_run = seed_rows(conn, seed)
                check(counts(conn) == first == actual and not any(second_run.values()),
                      "seeding twice adds no duplicates (rolled back)")
            finally:
                transaction.rollback()
    except (DatabaseError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1

    print("All checks passed." if not failures else f"{failures} check(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
