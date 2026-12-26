from contextlib import contextmanager
from datetime import datetime, timedelta
from uuid import uuid4

from app.auth import service
from app.auth.password import hash_password
from app.config import Settings


def settings() -> Settings:
    return Settings(
        jwt_secret="j" * 48,
        jwt_algorithm="HS256",
        jwt_expire_minutes=30,
        jwt_issuer="phr-api",
        jwt_audience="phr-client",
        csrf_secret="c" * 48,
        frontend_origin="http://localhost:3000",
        cookie_secure=False,
        cookie_samesite="lax",
        auth_cookie_name="phr_access",
        csrf_cookie_name="phr_csrf",
        login_max_failed_attempts=5,
        login_tracking_window_minutes=15,
        login_lockout_minutes=15,
        login_rate_limit_per_minute=5,
    )


class Result:
    def __init__(self, *, row=None, scalar=None):
        self.row = row
        self.scalar = scalar

    def mappings(self):
        return self

    def first(self):
        return self.row

    def scalar_one(self):
        return self.scalar


class FakeConnection:
    def __init__(self, row, now):
        self.row = row
        self.now = now
        self.calls: list[tuple[str, dict]] = []

    def execute(self, statement, params=None):
        sql = str(statement)
        params = params or {}
        self.calls.append((sql, params))
        if "SELECT c.employee_id" in sql:
            return Result(row=self.row)
        if "clock_timestamp()" in sql:
            return Result(scalar=self.now)
        return Result()


class FakeEngine:
    def __init__(self, conn):
        self.conn = conn

    @contextmanager
    def begin(self):
        yield self.conn

    @contextmanager
    def connect(self):
        yield self.conn


def account_row(now, *, role="employee", active=True, failures=0, locked_until=None):
    return {
        "employee_id": "E102",
        "password_hash": hash_password("correct-password"),
        "is_active": active,
        "failed_attempts": failures,
        "locked_until": locked_until,
        "updated_at": now - timedelta(minutes=2),
        "full_name": "Rohan Verma",
        "access_role": role,
    }


def test_invalid_password_lockout_is_row_locked_and_updates_fifth_failure(monkeypatch):
    now = datetime(2026, 12, 26, 12, 0)
    conn = FakeConnection(account_row(now, failures=4), now)
    monkeypatch.setattr(service, "get_engine", lambda: FakeEngine(conn))

    result = service.authenticate_login(
        "E102", "wrong-password", uuid4(), now + timedelta(minutes=30), settings()
    )

    assert result is None
    select_sql = conn.calls[0][0]
    assert "FOR UPDATE OF c" in select_sql
    update = next(params for sql, params in conn.calls if "UPDATE user_credentials" in sql)
    assert update["attempts"] == 5
    assert update["locked_until"] == now + timedelta(minutes=15)
    assert not any("INSERT INTO auth_sessions" in sql for sql, _ in conn.calls)


def test_unknown_employee_uses_dummy_hash_and_returns_no_account_detail(monkeypatch):
    now = datetime(2026, 12, 26, 12, 0)
    conn = FakeConnection(None, now)
    monkeypatch.setattr(service, "get_engine", lambda: FakeEngine(conn))

    result = service.authenticate_login(
        "E999", "wrong-password", uuid4(), now + timedelta(minutes=30), settings()
    )

    assert result is None
    assert len(conn.calls) == 1
    assert "FOR UPDATE OF c" in conn.calls[0][0]


def test_expired_lock_restarts_failure_window(monkeypatch):
    now = datetime(2026, 12, 26, 12, 0)
    row = account_row(
        now,
        failures=5,
        locked_until=now - timedelta(seconds=1),
    )
    row["updated_at"] = now - timedelta(minutes=15)
    conn = FakeConnection(row, now)
    monkeypatch.setattr(service, "get_engine", lambda: FakeEngine(conn))

    assert service.authenticate_login(
        "E102", "wrong-password", uuid4(), now + timedelta(minutes=30), settings()
    ) is None
    update = next(params for sql, params in conn.calls if "UPDATE user_credentials" in sql)
    assert update["attempts"] == 1
    assert update["locked_until"] is None


def test_active_lock_and_disabled_account_never_create_sessions(monkeypatch):
    now = datetime(2026, 12, 26, 12, 0)
    for row in (
        account_row(now, failures=5, locked_until=now + timedelta(minutes=1)),
        account_row(now, active=False),
    ):
        conn = FakeConnection(row, now)
        monkeypatch.setattr(service, "get_engine", lambda conn=conn: FakeEngine(conn))
        assert service.authenticate_login(
            "E102", "correct-password", uuid4(), now + timedelta(minutes=30), settings()
        ) is None
        assert not any("INSERT INTO auth_sessions" in sql for sql, _ in conn.calls)
        assert not any("UPDATE user_credentials" in sql for sql, _ in conn.calls)


def test_success_resets_failures_and_persists_session(monkeypatch):
    now = datetime(2026, 12, 26, 12, 0)
    row = account_row(now, role="hr", failures=3)
    conn = FakeConnection(row, now)
    monkeypatch.setattr(service, "get_engine", lambda: FakeEngine(conn))
    session_id = uuid4()
    expiry = now + timedelta(minutes=30)

    user = service.authenticate_login(
        "E102", "correct-password", session_id, expiry, settings()
    )

    assert user is not None
    assert user.role == "HR"
    assert "read_employee_leave" in user.permissions
    update_sql, update = next(
        (sql, params) for sql, params in conn.calls if "UPDATE user_credentials" in sql
    )
    assert "failed_attempts = 0" in update_sql
    assert "locked_until = NULL" in update_sql
    assert update["employee_id"] == "E102"
    assert update["now"] == now
    assert "INSERT INTO auth_sessions" in conn.calls[-1][0]
    assert conn.calls[-1][1] == {
        "session_id": session_id,
        "employee_id": "E102",
        "expires_at": expiry,
    }


def test_current_user_query_requires_live_session_and_active_account(monkeypatch):
    conn = FakeConnection(None, datetime(2026, 12, 26, 12, 0))
    monkeypatch.setattr(service, "get_engine", lambda: FakeEngine(conn))

    assert service.get_active_user("E102", uuid4()) is None
    sql = conn.calls[0][0]
    assert "s.revoked_at IS NULL" in sql
    assert "s.expires_at > CURRENT_TIMESTAMP" in sql
    assert "c.is_active = TRUE" in sql
    assert "s.employee_id = :employee_id" in sql


def test_logout_update_revokes_only_the_matching_active_session(monkeypatch):
    conn = FakeConnection(None, datetime(2026, 12, 26, 12, 0))
    monkeypatch.setattr(service, "get_engine", lambda: FakeEngine(conn))
    session_id = uuid4()

    service.revoke_session("E102", session_id)

    sql, params = conn.calls[0]
    assert "UPDATE auth_sessions SET revoked_at = CURRENT_TIMESTAMP" in sql
    assert "AND revoked_at IS NULL" in sql
    assert params == {"session_id": session_id, "employee_id": "E102"}
