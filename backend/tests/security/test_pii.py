from __future__ import annotations

import sys
from pathlib import Path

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
