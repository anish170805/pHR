"""Argon2id password hashing and verification through pwdlib."""

from __future__ import annotations

import secrets
from functools import lru_cache

from pwdlib import PasswordHash

_password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bool(_password_hash.verify(password, password_hash))
    except Exception:
        return False


@lru_cache(maxsize=1)
def dummy_password_hash() -> str:
    """One valid hash for comparable work when an employee ID does not exist."""
    return hash_password(secrets.token_urlsafe(32))
