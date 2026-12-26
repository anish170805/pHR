"""Reusable current-user, Origin, and CSRF request checks."""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import HTTPException, Request, status
from fastapi import Depends
from jwt import InvalidTokenError

from app.auth import service
from app.auth.csrf import validate_csrf_token
from app.auth.permissions import Permission, role_has_permission
from app.auth.service import UserIdentity
from app.auth.tokens import TokenClaims, decode_access_token
from app.config import Settings, get_settings


def unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "UNAUTHENTICATED", "message": "Authentication required."},
    )


def forbidden_csrf() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"code": "FORBIDDEN", "message": "Request could not be verified."},
    )


def require_origin(request: Request, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    received = request.headers.get("origin")
    if not received:
        raise forbidden_csrf()
    try:
        expected = urlsplit(settings.frontend_origin)
        actual = urlsplit(received)
        expected_origin = (expected.scheme.lower(), expected.netloc.lower())
        actual_origin = (actual.scheme.lower(), actual.netloc.lower())
    except ValueError:
        raise forbidden_csrf() from None
    if (
        expected.scheme.lower() not in {"http", "https"}
        or not expected.netloc
        or expected.path not in {"", "/"}
        or actual.path not in {"", "/"}
        or actual.username is not None
        or actual.password is not None
        or actual_origin != expected_origin
    ):
        raise forbidden_csrf()


def require_csrf(request: Request, binding: str, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    if not validate_csrf_token(
        request.cookies.get(settings.csrf_cookie_name),
        request.headers.get("x-csrf-token"),
        binding,
        settings.csrf_secret,
    ):
        raise forbidden_csrf()


def decode_request_token(request: Request, settings: Settings | None = None) -> TokenClaims:
    settings = settings or get_settings()
    token = request.cookies.get(settings.auth_cookie_name)
    if not token:
        raise unauthorized()
    try:
        return decode_access_token(token, settings)
    except InvalidTokenError:
        raise unauthorized() from None


def get_current_user(request: Request) -> UserIdentity:
    claims = decode_request_token(request)
    user = service.get_active_user(claims.employee_id, claims.session_id)
    if user is None:
        raise unauthorized()
    return user


def get_current_user_for_state_change(request: Request) -> UserIdentity:
    """Authenticate and enforce Origin plus session-bound CSRF for mutations.

    Use as a FastAPI dependency on every cookie-authenticated state-changing
    route (POST/PUT/PATCH/DELETE) other than login/logout, which have their own
    pre-login binding handling.
    """
    settings = get_settings()
    user = get_current_user(request)
    require_origin(request, settings)
    require_csrf(request, str(user.session_id), settings)
    return user


def has_permission(user: UserIdentity, permission: Permission) -> bool:
    """Check permission against the current role returned by PostgreSQL."""
    return role_has_permission(user.role, permission)


def permission_denied() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"code": "FORBIDDEN", "message": "You are not authorized to perform this action."},
    )


def require_permission(permission: Permission):
    """FastAPI dependency for endpoints requiring one role-derived permission."""

    def dependency(user: UserIdentity = Depends(get_current_user)) -> UserIdentity:
        if not has_permission(user, permission):
            raise permission_denied()
        return user

    return dependency


def authorize_employee_record(
    user: UserIdentity,
    target_employee_id: str,
    *,
    own_permission: Permission,
    other_employee_permission: Permission,
) -> UserIdentity:
    """Enforce owner access or the explicit permission for another employee."""
    target = target_employee_id.strip().upper()
    if target == user.employee_id.upper():
        if has_permission(user, own_permission):
            return user
        raise permission_denied()
    if has_permission(user, other_employee_permission):
        return user
    raise permission_denied()


def require_employee_record_access(
    *,
    own_permission: Permission,
    other_employee_permission: Permission,
):
    """Dependency for endpoints with a ``target_employee_id`` path parameter."""

    def dependency(
        target_employee_id: str,
        user: UserIdentity = Depends(get_current_user),
    ) -> UserIdentity:
        return authorize_employee_record(
            user,
            target_employee_id,
            own_permission=own_permission,
            other_employee_permission=other_employee_permission,
        )

    return dependency


def authorize_conversation_owner(
    user: UserIdentity, conversation_owner_id: str
) -> UserIdentity:
    """Conversation history is owner-only, including for HR and Admin."""
    if conversation_owner_id.strip().upper() != user.employee_id.upper():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": "Conversation not found."},
        )
    return user
