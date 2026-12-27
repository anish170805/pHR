"""Deterministic PII detection and selective redaction."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w-])", re.I)
_SSN = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}(?!\d)")
_PHONE = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)")
_INDIAN_PHONE = re.compile(
    r"""
    (?:
        # With country code: +91 / 0091, mobile or landline.
        (?<![\w+])(?:\+|00)91[ .-]?(?:\(0?\d{2,4}\)[ .-]?)?\d(?:[ .-]?\d){7,9}
      |
        # Mobile: 9876543210, 98765 43210, 987-654-3210, 09876543210, 91 9876543210.
        (?<![\w+-])(?:91[ -]|0[ -]?)?[6-9](?:\d{4}[ .-]?\d{5}|\d{2}[ .-]\d{3}[ .-]\d{4})
      |
        # Landline with STD code: 080-23456789, (080) 2345 6789.
        (?<![\w+-])(?:\(0\d{2,4}\)[ .-]?|0\d{2,4}[ .-])\d{3,4}[ .-]?\d{3,4}
    )
    (?!\w|-\d)
    """,
    re.X,
)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_EMPLOYEE_ID = re.compile(r"\bE\d{3,}\b", re.I)

# Role/team contacts published in the policy documents under data/policies.
# Only these stay visible; add new ones here when a policy publishes them.
_PUBLIC_EMAILS = frozenset(
    {
        "finance@acme.example",
        "hr@acme.example",
        "it-support@acme.example",
        "payroll@acme.example",
        "security@acme.example",
    }
)
_PUBLIC_PHONES = frozenset({"918000001911"})  # emergency helpdesk +91-80-0000-1911


def _redact_email(match: re.Match) -> str:
    # The pattern also captures markdown such as **hr@..., so ignore it in the lookup.
    address = match.group(0).lstrip("*_`'~|{").lower()
    return match.group(0) if address in _PUBLIC_EMAILS else "[REDACTED_EMAIL]"


def _redact_indian_phone(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group(0)).removeprefix("00")
    return match.group(0) if digits in _PUBLIC_PHONES else "[REDACTED_PHONE]"


def _luhn_valid(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def redact_pii(value: str) -> str:
    """Mask structured PII, keeping employee IDs and published team contacts."""
    if not isinstance(value, str):
        raise TypeError("PII redaction requires text")

    # Replace the most specific forms first so card numbers are not treated as phones.
    value = _CARD.sub(
        lambda match: "[REDACTED_PAYMENT_CARD]" if _luhn_valid(match.group(0)) else match.group(0),
        value,
    )
    value = _INDIAN_PHONE.sub(_redact_indian_phone, value)
    value = _SSN.sub("[REDACTED_SSN]", value)
    value = _PHONE.sub("[REDACTED_PHONE]", value)
    value = _EMAIL.sub(_redact_email, value)
    return value


def detect_pii(value: str) -> bool:
    """Return whether known structured PII remains after redaction."""
    return redact_pii(value) != value


__all__ = ["detect_pii", "redact_pii"]
