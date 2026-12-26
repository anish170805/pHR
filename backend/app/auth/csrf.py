"""HMAC-signed double-submit CSRF tokens bound to login or a JWT session."""

from __future__ import annotations

import hashlib
import hmac
import secrets


def create_csrf_token(binding: str, secret: str) -> str:
    nonce = secrets.token_urlsafe(24)
    unsigned = f"v1.{binding}.{nonce}"
    signature = hmac.new(secret.encode("utf-8"), unsigned.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{unsigned}.{signature}"


def _constant_time_equals(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def validate_csrf_token(cookie_value: str | None, header_value: str | None, binding: str, secret: str) -> bool:
    if not cookie_value or not header_value:
        return False
    if not _constant_time_equals(cookie_value, header_value):
        return False
    parts = cookie_value.split(".")
    if len(parts) != 4 or parts[0] != "v1" or parts[1] != binding or not parts[2]:
        return False
    unsigned = ".".join(parts[:3])
    try:
        signed = unsigned.encode("ascii")
    except UnicodeEncodeError:
        return False
    expected = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return _constant_time_equals(parts[3], expected)
