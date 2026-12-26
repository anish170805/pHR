from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.auth.agent_context import build_context_for_user
from app.auth.dependencies import (
    authorize_conversation_owner,
    authorize_employee_record,
    require_permission,
)
from app.auth.permissions import ROLE_PERMISSIONS, permissions_for_role
from app.auth.service import UserIdentity


def user(employee_id: str, role: str) -> UserIdentity:
    return UserIdentity(employee_id, role, "Synthetic User", uuid4())


def test_role_mapping_matches_current_supported_operations() -> None:
    expected = {
        "Employee": {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_own_leave",
        },
        "HR": {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_own_leave",
            "read_employee_leave",
            "read_hr_restricted_policies",
        },
        "IT": {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_it_restricted_policies",
        },
        "Admin": {
            "read_own_profile",
            "read_general_hr_policies",
            "read_general_it_policies",
            "read_own_leave",
            "read_employee_leave",
            "read_hr_restricted_policies",
            "read_it_restricted_policies",
        },
    }
    assert {role: set(permissions_for_role(role)) for role in expected} == expected
    assert "read_own_it_assets" not in set().union(*ROLE_PERMISSIONS.values())
    assert "manage_it_assets" not in set().union(*ROLE_PERMISSIONS.values())


def test_permission_dependency_uses_verified_role_mapping() -> None:
    employee = user("E102", "Employee")
    require_permission("read_own_leave")(employee)
    with pytest.raises(HTTPException) as exc:
        require_permission("read_employee_leave")(employee)
    assert exc.value.status_code == 403


def test_employee_record_access_checks_owner_and_privileged_permission() -> None:
    employee = user("E102", "Employee")
    assert authorize_employee_record(
        employee,
        "e102",
        own_permission="read_own_leave",
        other_employee_permission="read_employee_leave",
    ) is employee
    with pytest.raises(HTTPException) as exc:
        authorize_employee_record(
            employee,
            "E103",
            own_permission="read_own_leave",
            other_employee_permission="read_employee_leave",
        )
    assert exc.value.status_code == 403

    hr = user("E105", "HR")
    assert authorize_employee_record(
        hr,
        "E103",
        own_permission="read_own_leave",
        other_employee_permission="read_employee_leave",
    ) is hr


def test_agent_context_permissions_are_derived_from_authenticated_role() -> None:
    context = build_context_for_user(user("E108", "IT"), conversation_id="c1", channel="text")
    assert context.employee_id == "E108"
    assert context.role == "IT"
    assert "read_general_hr_policies" in context.permissions
    assert "read_general_it_policies" in context.permissions
    assert "read_it_restricted_policies" in context.permissions
    assert "read_own_leave" not in context.permissions


def test_conversations_are_owner_only_even_for_privileged_roles() -> None:
    hr = user("E105", "HR")
    assert authorize_conversation_owner(hr, "e105") is hr
    with pytest.raises(HTTPException) as exc:
        authorize_conversation_owner(hr, "E102")
    assert exc.value.status_code == 404

