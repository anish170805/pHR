"""Login, logout, CSRF bootstrap, and current-user endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from jwt import InvalidTokenError

from app.auth import service
from app.auth.csrf import create_csrf_token
from app.auth.dependencies import (
    get_current_user,
    require_csrf,
    require_origin,
)
from app.auth.rate_limit import login_rate_limiter
from app.auth.schemas import LoginRequest, LoginResponse, UserResponse
from app.auth.service import UserIdentity
from app.auth.tokens import create_access_token, decode_access_token
from app.config import get_settings
from app.voice.session_store import get_voice_session_store
from services.agent_service import get_session_store

router = APIRouter(prefix="/auth", tags=["auth"])
GENERIC_LOGIN_ERROR = {
    "code": "UNAUTHENTICATED",
    "message": "Invalid employee ID or password.",
}


def _set_csrf_cookie(response: Response, token: str, max_age: int) -> None:
    settings = get_settings()
    response.set_cookie(
        settings.csrf_cookie_name,
        token,
        max_age=max_age,
        path="/",
        secure=settings.cookie_secure,
        httponly=False,
        samesite=settings.cookie_samesite,
    )


def _clear_auth_cookies(response: Response) -> None:
    settings = get_settings()
    response.delete_cookie(
        settings.auth_cookie_name,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )
    response.delete_cookie(
        settings.csrf_cookie_name,
        path="/",
        secure=settings.cookie_secure,
        httponly=False,
        samesite=settings.cookie_samesite,
    )


@router.get("/csrf", status_code=status.HTTP_204_NO_CONTENT)
def csrf_bootstrap(request: Request, response: Response) -> None:
    """Issue a signed login or current-session CSRF cookie."""
    settings = get_settings()
    binding = "login"
    max_age = 600
    raw_token = request.cookies.get(settings.auth_cookie_name)
    if raw_token:
        try:
            claims = decode_access_token(raw_token, settings)
            # A revoked/expired session can still carry a syntactically valid
            # JWT. Only bind CSRF to it when the session is actually active;
            # otherwise issue the login-bound token so sign-in can succeed.
            if service.get_active_user(claims.employee_id, claims.session_id) is not None:
                binding = str(claims.session_id)
                max_age = max(1, int((claims.expires_at - datetime.now(timezone.utc)).total_seconds()))
        except InvalidTokenError:
            pass
    token = create_csrf_token(binding, settings.csrf_secret)
    _set_csrf_cookie(response, token, max_age=max_age)
    response.headers["Cache-Control"] = "no-store"


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, request: Request, response: Response) -> LoginResponse:
    settings = get_settings()
    require_origin(request, settings)
    require_csrf(request, "login", settings)

    ip = request.client.host if request.client is not None else "unknown"
    retry_after = login_rate_limiter.check(ip, limit=settings.login_rate_limit_per_minute)
    if retry_after:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": "RATE_LIMITED", "message": "Too many login attempts."},
            headers={"Retry-After": str(retry_after)},
        )

    now = datetime.now(timezone.utc)
    session_id = uuid4()
    expires_at = now + timedelta(minutes=settings.jwt_expire_minutes)
    user = service.authenticate_login(
        payload.employee_id,
        payload.password,
        session_id,
        expires_at,
        settings,
    )
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=GENERIC_LOGIN_ERROR)

    token, _, expires_at = create_access_token(
        user.employee_id,
        user.role,
        settings,
        now=now,
        session_id=session_id,
    )
    response.set_cookie(
        settings.auth_cookie_name,
        token,
        max_age=settings.jwt_expire_minutes * 60,
        expires=expires_at,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )
    _set_csrf_cookie(
        response,
        create_csrf_token(str(session_id), settings.csrf_secret),
        max_age=settings.jwt_expire_minutes * 60,
    )
    response.headers["Cache-Control"] = "no-store"
    return LoginResponse(employee_id=user.employee_id, role=user.role)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response) -> None:
    settings = get_settings()
    require_origin(request, settings)
    raw_token = request.cookies.get(settings.auth_cookie_name)
    claims = None
    if raw_token:
        try:
            claims = decode_access_token(raw_token, settings)
        except InvalidTokenError:
            claims = None
    binding = str(claims.session_id) if claims is not None else "login"
    require_csrf(request, binding, settings)
    if claims is not None:
        service.revoke_session(claims.employee_id, claims.session_id)
        get_session_store().clear_employee(claims.employee_id)
        get_voice_session_store().revoke_employee(claims.employee_id)
    _clear_auth_cookies(response)
    response.headers["Cache-Control"] = "no-store"


@router.get("/me", response_model=UserResponse)
def me(user: UserIdentity = Depends(get_current_user)) -> UserResponse:
    return UserResponse(employee_id=user.employee_id, role=user.role, full_name=user.full_name)
