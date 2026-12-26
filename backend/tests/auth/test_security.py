from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest
from jwt import InvalidTokenError

from app.auth.csrf import create_csrf_token, validate_csrf_token
from app.auth.password import hash_password, verify_password
from app.auth.rate_limit import LoginRateLimiter
from app.auth.service import failed_login_state
from app.auth.tokens import create_access_token, decode_access_token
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


def test_password_hash_is_argon2id_and_verifies() -> None:
    stored = hash_password("example-password-123")
    assert stored.startswith("$argon2id$")
    assert verify_password("example-password-123", stored)
    assert not verify_password("wrong-password", stored)


def test_jwt_requires_signature_issuer_audience_and_session_claims() -> None:
    config = settings()
    token, session_id, expires_at = create_access_token("E102", "Employee", config)
    claims = decode_access_token(token, config)
    assert claims.employee_id == "E102"
    assert claims.issued_role == "Employee"
    assert claims.session_id == session_id
    assert claims.expires_at == expires_at.replace(microsecond=0)

    with pytest.raises(InvalidTokenError):
        decode_access_token(
            token, Settings(**{**config.__dict__, "jwt_audience": "other-client"})
        )

    wrong_signature = jwt.encode(
        {
            "sub": "E102",
            "role": "Employee",
            "iat": 1,
            "exp": 9999999999,
            "iss": config.jwt_issuer,
            "aud": config.jwt_audience,
            "jti": str(session_id),
        },
        "x" * 48,
        algorithm="HS256",
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(wrong_signature, config)


def test_expired_jwt_is_rejected() -> None:
    config = settings()
    now = int(datetime.now(timezone.utc).timestamp())
    expired = jwt.encode(
        {
            "sub": "E102",
            "role": "Employee",
            "iat": now - 120,
            "exp": now - 60,
            "iss": config.jwt_issuer,
            "aud": config.jwt_audience,
            "jti": str(uuid4()),
        },
        config.jwt_secret,
        algorithm=config.jwt_algorithm,
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(expired, config)


def test_csrf_token_is_signed_and_bound_to_one_session() -> None:
    token = create_csrf_token("session-1", "s" * 48)
    assert validate_csrf_token(token, token, "session-1", "s" * 48)
    assert not validate_csrf_token(token, token, "session-2", "s" * 48)
    assert not validate_csrf_token(token, token + "x", "session-1", "s" * 48)
    tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
    assert not validate_csrf_token(tampered, tampered, "session-1", "s" * 48)


def test_login_limiter_allows_five_requests_then_returns_retry_seconds() -> None:
    limiter = LoginRateLimiter(limit=5, window_seconds=60)
    for second in range(5):
        assert limiter.check("client", now=float(second)) == 0
    assert limiter.check("client", now=5.0) == 55
    assert limiter.check("client", now=60.0) == 0


def test_lockout_threshold_and_tracking_window() -> None:
    config = settings()
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    attempts, lock_until = failed_login_state(4, now - timedelta(minutes=2), now, config)
    assert attempts == 5
    assert lock_until == now.replace(tzinfo=None) + timedelta(minutes=15)

    attempts, lock_until = failed_login_state(4, now - timedelta(minutes=16), now, config)
    assert attempts == 1
    assert lock_until is None

    attempts, lock_until = failed_login_state(
        5,
        now - timedelta(minutes=15),
        now,
        config,
        previous_lock_until=now - timedelta(seconds=1),
    )
    assert attempts == 1
    assert lock_until is None
