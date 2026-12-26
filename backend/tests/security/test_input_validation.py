from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.security.input_validation import AgentTurnRequest  # noqa: E402


def test_message_is_trimmed_and_conversation_id_is_validated() -> None:
    request = AgentTurnRequest(message="  policy question  ", conversation_id="conv_123")
    assert request.message == "policy question"


@pytest.mark.parametrize(
    "message,conversation_id",
    [("   ", "conv_123"), ("hello", "bad/id"), ("hello", ""), ("", "conv_123")],
)
def test_empty_or_invalid_request_fields_are_rejected(message, conversation_id) -> None:
    with pytest.raises(ValidationError):
        AgentTurnRequest(message=message, conversation_id=conversation_id)


def test_configured_message_limit_is_enforced(monkeypatch) -> None:
    monkeypatch.setenv("MAX_MESSAGE_LENGTH", "8")
    with pytest.raises(ValidationError):
        AgentTurnRequest(message="longer than eight", conversation_id="c1")
