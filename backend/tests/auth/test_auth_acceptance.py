"""Acceptance coverage for AUTH-27 through AUTH-35 plus rate limiting/CSRF."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import routes, service
from app.auth.csrf import create_csrf_token
from app.auth.dependencies import (
    get_current_user,
    get_current_user_for_state_change,
    require_employee_record_access,
    require_permission,
)
from app.auth.permissions import permissions_for_role
from app.auth.rate_limit import LoginRateLimiter
from app.auth.service import UserIdentity
from app.auth.tokens import create_access_token
from app.config import get_settings
from app.main import app

ORIGIN = "http://localhost:3000"


class StatefulFakeService:
    """In-memory stand-in for the database-backed auth service."""

    def __init__(self, accounts: dict[str, dict] | None = None) -> None:
        self.accounts = accounts or {
            "E102": {
                "password": "correct-password",
                "role": "Employee",
                "full_name": "Rohan Verma",
                "active": True,
            }
        }
        self.sessions: dict[UUID, dict] = {}

    def authenticate_login(
        self, employee_id, password, session_id, expires_at, _settings
    ) -> UserIdentity | None:
        account = self.accounts.get(employee_id)
        if account is None or not account["active"]:
            return None
        if account["password"] != password:
            return None
        self.sessions[session_id] = {
            "employee_id": employee_id,
            "expires_at": expires_at,
            "revoked": False,
        }
        return UserIdentity(
            employee_id, account["role"], account["full_name"], session_id
        )

    def get_active_user(self, employee_id, session_id) -> UserIdentity | None:
        session = self.sessions.get(session_id)
        if session is None or session["revoked"]:
            return None
        if session["employee_id"] != employee_id:
            return None
        if session["expires_at"] <= datetime.now(timezone.utc):
            return None
        account = self.accounts.get(employee_id)
        if account is None or not account["active"]:
            return None
        return UserIdentity(
            employee_id, account["role"], account["full_name"], session_id
        )

    def revoke_session(self, employee_id, session_id) -> None:
        session = self.sessions.get(session_id)
        if session is not None and session["employee_id"] == employee_id:
            session["revoked"] = True


def install_fake_service(monkeypatch, fake: StatefulFakeService) -> None:
    monkeypatch.setattr(routes, "login_rate_limiter", LoginRateLimiter())
    monkeypatch.setattr(service, "authenticate_login", fake.authenticate_login)
    monkeypatch.setattr(service, "get_active_user", fake.get_active_user)
    monkeypatch.setattr(service, "revoke_session", fake.revoke_session)


def login(client: TestClient, employee_id: str = "E102", password: str = "correct-password"):
    assert client.get("/auth/csrf").status_code == 204
    login_csrf = client.cookies.get("phr_csrf")
    response = client.post(
        "/auth/login",
        headers={"Origin": ORIGIN, "X-CSRF-Token": login_csrf},
        json={"employee_id": employee_id, "password": password},
    )
    return response, login_csrf


def protected_app() -> FastAPI:
    test_app = FastAPI()

    @test_app.get("/test/privileged")
    def privileged(_user=Depends(require_permission("read_employee_leave"))):
        return {"ok": True}

    @test_app.get("/test/hr-restricted")
    def hr_restricted(_user=Depends(require_permission("read_hr_restricted_policies"))):
        return {"ok": True}

    @test_app.get("/test/it-restricted")
    def it_restricted(_user=Depends(require_permission("read_it_restricted_policies"))):
        return {"ok": True}

    @test_app.get("/test/own-leave")
    def own_leave(_user=Depends(require_permission("read_own_leave"))):
        return {"ok": True}

    @test_app.get("/test/employees/{target_employee_id}/leave")
    def employee_record(
        target_employee_id,
        _user=Depends(
            require_employee_record_access(
                own_permission="read_own_leave",
                other_employee_permission="read_employee_leave",
            )
        ),
    ):
        return {"employee_id": target_employee_id}

    @test_app.post("/test/state-change")
    def state_change(_user=Depends(get_current_user_for_state_change)):
        return {"ok": True}

    return test_app


def test_auth_27_valid_login_authenticates_and_sets_session_cookies(monkeypatch) -> None:
    fake = StatefulFakeService()
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        response, login_csrf = login(client)

        assert response.status_code == 200
        assert response.json() == {"employee_id": "E102", "role": "Employee"}
        assert client.cookies.get("phr_access")
        assert client.cookies.get("phr_csrf") != login_csrf
        set_cookies = response.headers.get_list("set-cookie")
        auth_cookie = next(c for c in set_cookies if c.lower().startswith("phr_access="))
        assert "httponly" in auth_cookie.lower()
        me = client.get("/auth/me")
        assert me.status_code == 200
        assert me.json() == {
            "employee_id": "E102",
            "role": "Employee",
            "full_name": "Rohan Verma",
        }


def test_auth_28_invalid_password_returns_generic_401(monkeypatch) -> None:
    fake = StatefulFakeService()
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        wrong_password, _ = login(client, password="wrong-password")
        unknown_user, _ = login(client, employee_id="E999")

        assert wrong_password.status_code == 401
        assert unknown_user.status_code == 401
        assert wrong_password.json()["error"]["code"] == "UNAUTHENTICATED"
        assert unknown_user.json()["error"]["code"] == "UNAUTHENTICATED"
        assert (
            wrong_password.json()["error"]["message"]
            == unknown_user.json()["error"]["message"]
        )
        assert client.cookies.get("phr_access") is None


def test_auth_29_disabled_account_is_rejected_and_live_session_invalidated(monkeypatch) -> None:
    fake = StatefulFakeService()
    fake.accounts["E102"]["active"] = False
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        rejected, _ = login(client)
        assert rejected.status_code == 401
        assert client.cookies.get("phr_access") is None

    fake.accounts["E102"]["active"] = True
    with TestClient(app) as client:
        accepted, _ = login(client)
        assert accepted.status_code == 200
        assert client.get("/auth/me").status_code == 200
        fake.accounts["E102"]["active"] = False
        assert client.get("/auth/me").status_code == 401


def test_auth_30_expired_and_tampered_jwt_return_401(monkeypatch) -> None:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expired, _, _ = create_access_token(
        "E102", "Employee", settings, now=now - timedelta(hours=1)
    )
    valid, _, _ = create_access_token("E102", "Employee", settings)
    tampered = valid[:-1] + ("a" if valid[-1] != "a" else "b")
    wrong_signature = jwt.encode(
        {
            "sub": "E102",
            "role": "Employee",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=30)).timestamp()),
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
            "jti": str(uuid4()),
        },
        "x" * 48,
        algorithm=settings.jwt_algorithm,
    )
    lookups: list[str] = []
    monkeypatch.setattr(
        service,
        "get_active_user",
        lambda employee_id, _session_id: lookups.append(employee_id),
    )

    with TestClient(app) as client:
        for token in (expired, tampered, wrong_signature):
            client.cookies.set("phr_access", token)
            response = client.get("/auth/me")
            assert response.status_code == 401
            assert response.json()["error"]["code"] == "UNAUTHENTICATED"

    assert lookups == []


def test_auth_31_missing_authentication_returns_401(monkeypatch) -> None:
    monkeypatch.setattr(routes, "login_rate_limiter", LoginRateLimiter())
    with TestClient(app) as client:
        response = client.get("/auth/me")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"

    test_app = protected_app()
    with TestClient(test_app) as client:
        state_change = client.post(
            "/test/state-change", headers={"Origin": ORIGIN}
        )
    assert state_change.status_code == 401


def test_auth_32_employee_cannot_use_privileged_endpoint(monkeypatch) -> None:
    employee = UserIdentity("E102", "Employee", "Rohan Verma", uuid4())
    test_app = protected_app()
    test_app.dependency_overrides[get_current_user] = lambda: employee

    with TestClient(test_app) as client:
        response = client.get("/test/privileged")

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "FORBIDDEN"


def test_auth_33_employee_cannot_access_another_employees_record(monkeypatch) -> None:
    employee = UserIdentity("E102", "Employee", "Rohan Verma", uuid4())
    hr = UserIdentity("E105", "HR", "Meera Nair", uuid4())
    test_app = protected_app()

    test_app.dependency_overrides[get_current_user] = lambda: employee
    with TestClient(test_app) as client:
        own = client.get("/test/employees/e102/leave")
        other = client.get("/test/employees/E103/leave")
    assert own.status_code == 200
    assert other.status_code == 403
    assert other.json()["detail"]["code"] == "FORBIDDEN"

    test_app.dependency_overrides[get_current_user] = lambda: hr
    with TestClient(test_app) as client:
        hr_other = client.get("/test/employees/E103/leave")
    assert hr_other.status_code == 200


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        (
            "Employee",
            {
                "/test/own-leave": 200,
                "/test/privileged": 403,
                "/test/hr-restricted": 403,
                "/test/it-restricted": 403,
            },
        ),
        (
            "HR",
            {
                "/test/own-leave": 200,
                "/test/privileged": 200,
                "/test/hr-restricted": 200,
                "/test/it-restricted": 403,
            },
        ),
        (
            "IT",
            {
                "/test/own-leave": 403,
                "/test/privileged": 403,
                "/test/hr-restricted": 403,
                "/test/it-restricted": 200,
            },
        ),
        (
            "Admin",
            {
                "/test/own-leave": 200,
                "/test/privileged": 200,
                "/test/hr-restricted": 200,
                "/test/it-restricted": 200,
            },
        ),
    ],
)
def test_auth_34_all_four_roles_have_correct_permissions(role, expected) -> None:
    test_app = protected_app()
    user = UserIdentity("E102", role, "Synthetic User", uuid4())
    test_app.dependency_overrides[get_current_user] = lambda: user

    with TestClient(test_app) as client:
        actual = {path: client.get(path).status_code for path in expected}

    assert actual == expected
    assert permissions_for_role(role)


def test_auth_35_logout_revokes_session_and_rejects_subsequent_requests(monkeypatch) -> None:
    fake = StatefulFakeService()
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        accepted, _ = login(client)
        assert accepted.status_code == 200
        auth_token = client.cookies.get("phr_access")
        session_csrf = client.cookies.get("phr_csrf")
        assert client.get("/auth/me").status_code == 200

        logout = client.post(
            "/auth/logout",
            headers={"Origin": ORIGIN, "X-CSRF-Token": session_csrf},
        )
        assert logout.status_code == 204
        assert client.get("/auth/me").status_code == 401

        # Even replaying the captured token must not revive the revoked session.
        client.cookies.set("phr_access", auth_token)
        replayed = client.get("/auth/me")
        assert replayed.status_code == 401

    assert all(session["revoked"] for session in fake.sessions.values())


def test_login_succeeds_with_revoked_auth_cookie(monkeypatch) -> None:
    fake = StatefulFakeService()
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        accepted, _ = login(client)
        assert accepted.status_code == 200
        auth_token = client.cookies.get("phr_access")
        session_csrf = client.cookies.get("phr_csrf")
        logout = client.post(
            "/auth/logout",
            headers={"Origin": ORIGIN, "X-CSRF-Token": session_csrf},
        )
        assert logout.status_code == 204

        # Simulate a browser that still holds the revoked JWT cookie.
        client.cookies.set("phr_access", auth_token)
        retry, _ = login(client)

    assert retry.status_code == 200


def test_login_rate_limit_returns_429_with_retry_after_and_blocks_authentication(monkeypatch) -> None:
    fake = StatefulFakeService()
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        for _ in range(5):
            response, _ = login(client, password="wrong-password")
            assert response.status_code == 401
        limited, _ = login(client)

    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "RATE_LIMITED"
    assert int(limited.headers["Retry-After"]) >= 1
    assert fake.sessions == {}


def test_cookie_authenticated_state_change_requires_origin_and_session_csrf(monkeypatch) -> None:
    settings = get_settings()
    session_id = uuid4()
    user = UserIdentity("E102", "Employee", "Rohan Verma", session_id)
    token, _, _ = create_access_token("E102", "Employee", settings, session_id=session_id)
    active = {"value": True}
    monkeypatch.setattr(
        service,
        "get_active_user",
        lambda _employee_id, _session_id: user if active["value"] else None,
    )
    session_csrf = create_csrf_token(str(session_id), settings.csrf_secret)
    login_csrf = create_csrf_token("login", settings.csrf_secret)
    test_app = protected_app()

    with TestClient(test_app) as client:
        client.cookies.set("phr_access", token)
        client.cookies.set("phr_csrf", session_csrf)

        missing_header = client.post(
            "/test/state-change", headers={"Origin": ORIGIN}
        )
        wrong_header = client.post(
            "/test/state-change",
            headers={"Origin": ORIGIN, "X-CSRF-Token": login_csrf},
        )
        bad_origin = client.post(
            "/test/state-change",
            headers={"Origin": "https://attacker.invalid", "X-CSRF-Token": session_csrf},
        )
        accepted = client.post(
            "/test/state-change",
            headers={"Origin": ORIGIN, "X-CSRF-Token": session_csrf},
        )
        active["value"] = False
        revoked = client.post(
            "/test/state-change",
            headers={"Origin": ORIGIN, "X-CSRF-Token": session_csrf},
        )

    assert missing_header.status_code == 403
    assert wrong_header.status_code == 403
    assert bad_origin.status_code == 403
    assert accepted.status_code == 200
    assert revoked.status_code == 401


def test_login_and_logout_csrf_checks_reject_malformed_headers_without_500(monkeypatch) -> None:
    fake = StatefulFakeService()
    install_fake_service(monkeypatch, fake)

    with TestClient(app) as client:
        assert client.get("/auth/csrf").status_code == 204
        csrf = client.cookies.get("phr_csrf")
        non_ascii = client.post(
            "/auth/login",
            headers={"Origin": ORIGIN, "X-CSRF-Token": bytes([0xE9])},
            json={"employee_id": "E102", "password": "correct-password"},
        )
        malformed_origin = client.post(
            "/auth/login",
            headers={"Origin": "http://[::1", "X-CSRF-Token": csrf},
            json={"employee_id": "E102", "password": "correct-password"},
        )
        assert non_ascii.status_code == 403
        assert malformed_origin.status_code == 403

        accepted, _ = login(client)
        assert accepted.status_code == 200
        session_csrf = client.cookies.get("phr_csrf")
        logout_bad_origin = client.post(
            "/auth/logout",
            headers={"Origin": "https://attacker.invalid", "X-CSRF-Token": session_csrf},
        )
        assert logout_bad_origin.status_code == 403
        assert client.get("/auth/me").status_code == 200
