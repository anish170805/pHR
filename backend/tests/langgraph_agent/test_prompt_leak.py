from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.greetings import WELCOME  # noqa: E402
from langgraph_agent.nodes import fixed_response as fixed  # noqa: E402
from langgraph_agent.nodes.output_validation_node import validate_output  # noqa: E402


def _errors(text: str) -> list[str]:
    state = {"response": text, "routes": ["CLARIFY"], "citations": [], "citation_ids": []}
    return validate_output(state)["validation_errors"]


@pytest.mark.parametrize(
    "text",
    [
        "Sure: Answer the current message using only the policy sources and employee record given.",
        "**You are the intent router** for pHR,\nan employee HR and IT helpdesk.",
        "CHOOSE EXACTLY ONE read-only employee-record tool for the current message",
    ],
)
def test_blocks_copied_prompt_text(text: str) -> None:
    assert "SYSTEM_PROMPT_LEAKED" in _errors(text)


@pytest.mark.parametrize(
    "text",
    [
        WELCOME,
        fixed.REJECT_MESSAGE,
        fixed.CLARIFY_MESSAGE,
        fixed.VOICE_REJECT_MESSAGE,
        fixed.VOICE_CLARIFY_MESSAGE,
        fixed.UNAVAILABLE_MESSAGE,
        "Name: Asha. Employee ID: E102. Department: IT. Job title: Analyst. Manager: Ravi.",
        "You have 6 casual leave days left. Can I help with anything else?",
    ],
)
def test_allows_normal_replies(text: str) -> None:
    assert _errors(text) == []
