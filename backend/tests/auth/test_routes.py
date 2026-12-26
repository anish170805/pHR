from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi.testclient import TestClient

from app.auth import routes, service
from app.auth.rate_limit import LoginRateLimiter
from app.auth.service import UserIdentity
from app.auth.tokens import create_access_token
from app.main import app
from app.config import get_settings


def test_login_me_and_logout_use_session_bound_cookies(monkeypatch) -> None:
    login_rate_limiter = LoginRateLimiter()
    monkeypatch.setattr(routes, "login_rate_limiter", login_rate_limiter)
    made_sessions: list[UUID] = []
    revoked: list[tuple[str, UUID]] = []

    def fake_login(employee_id, _password, session_id, _expires_at, _settings):
        made_sessions.append(session_id)
        return UserIdentity(employee_id, "Employee", "Rohan Verma", session_id)

    def fake_current_user(employee_id, session_id):
        return UserIdentity(employee_id, "HR", "Rohan Verma", session_id)

    def fake_revoke(employee_id, session_id):
        revoked.append((employee_id, session_id))

    monkeypatch.setattr(service, "authenticate_login", fake_login)
    monkeypatch.setattr(service, "get_active_user", fake_current_user)
    monkeypatch.setattr(service, "revoke_session", fake_revoke)

    with TestClient(app) as client:
        bootstrap = client.get("/auth/csrf")
        assert bootstrap.status_code == 204
        login_csrf = client.cookies.get("phr_csrf")
        assert login_csrf

        login_response = client.post(
            "/auth/login",
            headers={"Origin": "http://localhost:3000", "X-CSRF-Token": login_csrf},
            json={"employee_id": "E102", "password": "example-password"},
        )
        assert login_response.status_code == 200
        assert login_response.json() == {"employee_id": "E102", "role": "Employee"}
        set_cookies = login_response.headers.get_list("set-cookie")
        auth_cookie = next(cookie.lower() for cookie in set_cookies if cookie.startswith("phr_access="))
        csrf_cookie = next(cookie.lower() for cookie in set_cookies if cookie.startswith("phr_csrf="))
        assert "httponly" in auth_cookie
        assert "httponly" not in csrf_cookie
        current_csrf = client.cookies.get("phr_csrf")
        assert current_csrf and current_csrf != login_csrf

        me_response = client.get("/auth/me")
        assert me_response.status_code == 200
        assert me_response.json()["role"] == "HR"

        logout_response = client.post(
            "/auth/logout",
            headers={"Origin": "http://localhost:3000", "X-CSRF-Token": current_csrf},
        )
        assert logout_response.status_code == 204
        assert revoked == [("E102", made_sessions[0])]
        cleared = logout_response.headers.get_list("set-cookie")
        assert len(cleared) == 2
        assert all("max-age=0" in cookie.lower() for cookie in cleared)


def test_login_rejects_bad_origin_and_csrf_before_authentication(monkeypatch) -> None:
    called = []
    monkeypatch.setattr(routes, "login_rate_limiter", LoginRateLimiter())
    monkeypatch.setattr(service, "authenticate_login", lambda *args: called.append(args))

    with TestClient(app) as client:
        client.get("/auth/csrf")
        csrf = client.cookies.get("phr_csrf")
        bad_origin = client.post(
            "/auth/login",
            headers={"Origin": "https://attacker.invalid", "X-CSRF-Token": csrf},
            json={"employee_id": "E102", "password": "wrong"},
        )
        bad_header = client.post(
            "/auth/login",
            headers={"Origin": "http://localhost:3000", "X-CSRF-Token": "wrong"},
            json={"employee_id": "E102", "password": "wrong"},
        )

    assert bad_origin.status_code == 403
    assert bad_header.status_code == 403
    assert called == []


def test_logout_requires_csrf_even_without_an_access_cookie() -> None:
    with TestClient(app) as client:
        response = client.post("/auth/logout", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 403


def test_login_errors_are_generic_and_ip_rate_limit_is_enforced(monkeypatch) -> None:
    limiter = LoginRateLimiter(limit=5, window_seconds=60)
    monkeypatch.setattr(routes, "login_rate_limiter", limiter)
    calls = []
    monkeypatch.setattr(service, "authenticate_login", lambda *args: calls.append(args))

    with TestClient(app) as client:
        client.get("/auth/csrf")
        csrf = client.cookies.get("phr_csrf")
        errors = []
        for employee_id in ("E102", "E999", "E102", "E999", "E102"):
            result = client.post(
                "/auth/login",
                headers={"Origin": "http://localhost:3000", "X-CSRF-Token": csrf},
                json={"employee_id": employee_id, "password": "bad"},
            )
            assert result.status_code == 401
            errors.append(result.json()["error"])
        limited = client.post(
            "/auth/login",
            headers={"Origin": "http://localhost:3000", "X-CSRF-Token": csrf},
            json={"employee_id": "E999", "password": "bad"},
        )

    assert all(
        (error["code"], error["message"]) == (errors[0]["code"], errors[0]["message"])
        for error in errors
    )
    assert "Authentication required." in str(errors[0])
    assert limited.status_code == 429
    assert limited.headers.get("retry-after")
    assert len(calls) == 5


def test_me_rejects_expired_invalid_revoked_and_disabled_sessions(monkeypatch) -> None:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expired, _, _ = create_access_token(
        "E102", "Employee", settings, now=now - timedelta(hours=1)
    )
    valid, _, _ = create_access_token("E102", "Employee", settings)
    invalid = valid[:-1] + ("a" if valid[-1] != "a" else "b")
    lookup_calls = []
    monkeypatch.setattr(
        service,
        "get_active_user",
        lambda employee_id, session_id: lookup_calls.append((employee_id, session_id)),
    )

    with TestClient(app) as client:
        client.cookies.set("phr_access", expired)
        expired_response = client.get("/auth/me")
        client.cookies.set("phr_access", invalid)
        invalid_response = client.get("/auth/me")
        client.cookies.set("phr_access", valid)
        revoked_response = client.get("/auth/me")

    assert expired_response.status_code == 401
    assert invalid_response.status_code == 401
    assert revoked_response.status_code == 401
    # Expired and invalid tokens are rejected before a DB session lookup.
    assert len(lookup_calls) == 1
