from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.security.pii import detect_pii, redact_pii  # noqa: E402


def test_redacts_email_phone_ssn_and_valid_payment_card_but_keeps_employee_id() -> None:
    text = "E102: ada@example.com, (212) 555-0199, 123-45-6789, 4111 1111 1111 1111"
    redacted = redact_pii(text)
    assert "E102" in redacted
    assert "ada@example.com" not in redacted
    assert "212) 555-0199" not in redacted
    assert "123-45-6789" not in redacted
    assert "4111 1111 1111 1111" not in redacted
    assert redacted.count("[REDACTED_") == 4


def test_does_not_redact_non_luhn_number_as_payment_card() -> None:
    assert redact_pii("reference 4111 1111 1111 1112") == "reference 4111 1111 1111 1112"


def test_detection_reports_structured_pii() -> None:
    assert detect_pii("contact: person@example.org")
    assert not detect_pii("employee E102 asked about annual leave")


def test_redacts_email_before_sentence_ending_period() -> None:
    assert redact_pii("Contact user@example.com.") == "Contact [REDACTED_EMAIL]."


@pytest.mark.parametrize(
    "contact",
    [
        "it-support@acme.example",
        "HR@acme.example",
        "**payroll@acme.example**",
        "finance@acme.example",
        "security@acme.example.",
        "+91-80-0000-1911",
        "+91 80 0000 1911",
    ],
)
def test_keeps_published_team_contacts(contact: str) -> None:
    assert redact_pii(f"Contact {contact}") == f"Contact {contact}"


def test_redacts_personal_employee_email() -> None:
    assert redact_pii("rohan.verma@acme.example") == "[REDACTED_EMAIL]"


@pytest.mark.parametrize(
    "number",
    [
        "9876543210",
        "98765 43210",
        "987-654-3210",
        "09876543210",
        "91 9876543210",
        "+91 98765 43210",
        "+91-9876543210",
        "+919876543210",
        "00919876543210",
        "+91 987-654-3210",
        "+91-80-2345-6789",
        "080-23456789",
        "(080) 2345 6789",
    ],
)
def test_redacts_indian_phone_numbers(number: str) -> None:
    assert redact_pii(f"Call {number}.") == "Call [REDACTED_PHONE]."


@pytest.mark.parametrize(
    "text",
    [
        "2026-12-28 to 2026-12-31",
        "07/2026, E102, 48 days",
        "550e8400-e29b-41d4-a716-446655440000",
        "INR 1500000",
    ],
)
def test_leaves_ordinary_numbers_alone(text: str) -> None:
    assert redact_pii(text) == text
