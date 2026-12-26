"""Canonical role and permission mapping for operations supported in v1."""

from __future__ import annotations

from typing import Final, Literal

Permission = Literal[
    "read_own_profile",
    "read_general_hr_policies",
    "read_general_it_policies",
    "read_own_leave",
    "read_employee_leave",
    "read_hr_restricted_policies",
    "read_own_it_assets",
    "manage_it_assets",
    "read_it_restricted_policies",
]

ROLE_NAMES: Final[dict[str, str]] = {
    "employee": "Employee",
    "hr": "HR",
    "it": "IT",
    "admin": "Admin",
}

ROLE_PERMISSIONS: Final[dict[str, frozenset[Permission]]] = {
    "Employee": frozenset(
        {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_own_leave",
        }
    ),
    "HR": frozenset(
        {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_own_leave",
            "read_employee_leave",
            "read_hr_restricted_policies",
        }
    ),
    # IT has no leave or asset MCP operation in the current server.
    "IT": frozenset(
        {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_it_restricted_policies",
        }
    ),
    "Admin": frozenset(
        {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_own_leave",
            "read_employee_leave",
            "read_hr_restricted_policies",
            "read_it_restricted_policies",
        }
    ),
}


def canonical_role(value: str) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    return ROLE_NAMES.get(value.lower())


def permissions_for_role(role: str) -> tuple[Permission, ...]:
    canonical = canonical_role(role)
    if canonical is None:
        raise ValueError("Unknown role.")
    return tuple(sorted(ROLE_PERMISSIONS[canonical]))


def role_has_permission(role: str, permission: str) -> bool:
    canonical = canonical_role(role)
    return canonical is not None and permission in ROLE_PERMISSIONS[canonical]
