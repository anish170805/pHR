"""Deterministic PII detection and selective redaction."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w-])", re.I)
_SSN = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}(?!\d)")
_PHONE = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\w)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_EMPLOYEE_ID = re.compile(r"\bE\d{3,}\b", re.I)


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
    """Mask structured PII while preserving pHR employee IDs such as E102."""
    if not isinstance(value, str):
        raise TypeError("PII redaction requires text")

    # Replace the most specific forms first so card numbers are not treated as phones.
    value = _CARD.sub(
        lambda match: "[REDACTED_PAYMENT_CARD]" if _luhn_valid(match.group(0)) else match.group(0),
        value,
    )
    value = _SSN.sub("[REDACTED_SSN]", value)
    value = _PHONE.sub("[REDACTED_PHONE]", value)
    value = _EMAIL.sub("[REDACTED_EMAIL]", value)
    return value


def detect_pii(value: str) -> bool:
    """Return whether known structured PII remains after redaction."""
    return redact_pii(value) != value


__all__ = ["detect_pii", "redact_pii"]
