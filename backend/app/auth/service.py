"""Database operations for authentication and revocable sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import text

from app.auth.password import dummy_password_hash, verify_password
from app.auth.permissions import canonical_role, permissions_for_role
from app.config import Settings
from db.connection import get_engine


@dataclass(frozen=True)
class UserIdentity:
    employee_id: str
    role: str
    full_name: str
    session_id: UUID

    @property
    def permissions(self) -> tuple[str, ...]:
        return permissions_for_role(self.role)


def _canonical_role(value: str) -> str | None:
    return canonical_role(value)


def _naive_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def failed_login_state(
    failed_attempts: int,
    updated_at: datetime | None,
    now_utc: datetime,
    settings: Settings,
    *,
    previous_lock_until: datetime | None = None,
) -> tuple[int, datetime | None]:
    """Calculate the atomic lockout update after one invalid password."""
    previous_time = _naive_utc(updated_at)
    lock_until = _naive_utc(previous_lock_until)
    now = _naive_utc(now_utc)
    if now is None:
        raise ValueError("now_utc is required")
    window_start = now - timedelta(minutes=settings.login_tracking_window_minutes)
    if lock_until is not None and lock_until <= now:
        previous_failures = 0
    else:
        previous_failures = failed_attempts if previous_time and previous_time >= window_start else 0
    next_attempts = previous_failures + 1
    locked_until = (
        now + timedelta(minutes=settings.login_lockout_minutes)
        if next_attempts >= settings.login_max_failed_attempts
        else None
    )
    return next_attempts, locked_until


def authenticate_login(
    employee_id: str,
    password: str,
    session_id: UUID,
    expires_at: datetime,
    settings: Settings,
) -> UserIdentity | None:
    """Verify credentials and atomically record failure or create a session."""
    engine = get_engine()
    with engine.begin() as conn:
        row = conn.execute(
            text(
                "SELECT c.employee_id, c.password_hash, c.is_active, "
                "c.failed_attempts, c.locked_until, c.updated_at, "
                "e.full_name, e.access_role "
                "FROM user_credentials AS c "
                "JOIN employees AS e USING (employee_id) "
                "WHERE c.employee_id = :employee_id "
                "FOR UPDATE OF c"
            ),
            {"employee_id": employee_id},
        ).mappings().first()

        if row is None:
            verify_password(password, dummy_password_hash())
            return None

        password_ok = verify_password(password, row["password_hash"])
        now = conn.execute(text("SELECT clock_timestamp() AT TIME ZONE 'UTC'")).scalar_one()
        locked_until = _naive_utc(row["locked_until"])
        if locked_until is not None and locked_until > now:
            return None
        if not row["is_active"]:
            return None
        if not password_ok:
            failed_attempts, next_lock = failed_login_state(
                row["failed_attempts"],
                row["updated_at"],
                now,
                settings,
                previous_lock_until=locked_until,
            )
            conn.execute(
                text(
                    "UPDATE user_credentials SET failed_attempts = :attempts, "
                    "locked_until = :locked_until, updated_at = :now "
                    "WHERE employee_id = :employee_id"
                ),
                {
                    "attempts": failed_attempts,
                    "locked_until": next_lock,
                    "now": now,
                    "employee_id": employee_id,
                },
            )
            return None

        role = _canonical_role(row["access_role"])
        if role is None:
            return None

        conn.execute(
            text(
                "UPDATE user_credentials SET failed_attempts = 0, locked_until = NULL, "
                "updated_at = :now WHERE employee_id = :employee_id"
            ),
            {"now": now, "employee_id": employee_id},
        )
        conn.execute(
            text(
                "INSERT INTO auth_sessions (session_id, employee_id, expires_at) "
                "VALUES (:session_id, :employee_id, :expires_at)"
            ),
            {"session_id": session_id, "employee_id": employee_id, "expires_at": expires_at},
        )
        return UserIdentity(employee_id, role, row["full_name"], session_id)


def get_active_user(employee_id: str, session_id: UUID) -> UserIdentity | None:
    with get_engine().connect() as conn:
        row = conn.execute(
            text(
                "SELECT e.employee_id, e.full_name, e.access_role, s.session_id "
                "FROM auth_sessions AS s "
                "JOIN employees AS e ON e.employee_id = s.employee_id "
                "JOIN user_credentials AS c ON c.employee_id = e.employee_id "
                "WHERE s.session_id = :session_id AND s.employee_id = :employee_id "
                "AND s.revoked_at IS NULL AND s.expires_at > CURRENT_TIMESTAMP "
                "AND c.is_active = TRUE"
            ),
            {"session_id": session_id, "employee_id": employee_id},
        ).mappings().first()
    if row is None:
        return None
    role = _canonical_role(row["access_role"])
    if role is None:
        return None
    return UserIdentity(row["employee_id"], role, row["full_name"], row["session_id"])


def revoke_session(employee_id: str, session_id: UUID) -> None:
    with get_engine().begin() as conn:
        conn.execute(
            text(
                "UPDATE auth_sessions SET revoked_at = CURRENT_TIMESTAMP "
                "WHERE session_id = :session_id AND employee_id = :employee_id "
                "AND revoked_at IS NULL"
            ),
            {"session_id": session_id, "employee_id": employee_id},
        )
