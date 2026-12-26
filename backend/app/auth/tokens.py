"""JWT creation and strict validation for cookie-backed auth sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import jwt
from jwt import InvalidTokenError

from app.config import Settings


@dataclass(frozen=True)
class TokenClaims:
    employee_id: str
    issued_role: str
    session_id: UUID
    expires_at: datetime


def create_access_token(
    employee_id: str,
    role: str,
    settings: Settings,
    *,
    now: datetime | None = None,
    session_id: UUID | None = None,
) -> tuple[str, UUID, datetime]:
    issued_at = now or datetime.now(timezone.utc)
    if issued_at.tzinfo is None:
        issued_at = issued_at.replace(tzinfo=timezone.utc)
    issued_at = issued_at.astimezone(timezone.utc)
    expires_at = issued_at + timedelta(minutes=settings.jwt_expire_minutes)
    token_id = session_id or uuid4()
    payload = {
        "sub": employee_id,
        "role": role,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "jti": str(token_id),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, token_id, expires_at


def decode_access_token(token: str, settings: Settings) -> TokenClaims:
    payload = jwt.decode(
        token,
        settings.jwt_secret,
        algorithms=[settings.jwt_algorithm],
        issuer=settings.jwt_issuer,
        audience=settings.jwt_audience,
        options={"require": ["sub", "role", "iat", "exp", "iss", "aud", "jti"]},
    )
    employee_id = payload.get("sub")
    role = payload.get("role")
    if not isinstance(employee_id, str) or not employee_id:
        raise InvalidTokenError("Invalid subject.")
    if not isinstance(role, str) or not role:
        raise InvalidTokenError("Invalid role claim.")
    try:
        session_id = UUID(str(payload["jti"]))
    except (ValueError, TypeError, AttributeError) as exc:
        raise InvalidTokenError("Invalid session id.") from exc
    expires_at = datetime.fromtimestamp(int(payload["exp"]), timezone.utc)
    return TokenClaims(employee_id, role, session_id, expires_at)
