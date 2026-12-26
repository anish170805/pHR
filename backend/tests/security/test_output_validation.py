from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.security.output_validation import OutputSecurityError, validate_agent_response  # noqa: E402
from langgraph_agent.models.schema import AgentResponse, Citation  # noqa: E402

_CITATION = Citation(
    document_title="Leave Policy",
    document_id="HR-001",
    section_path="Leave Policy > Balance",
    version="1.0",
)


def test_validates_citations_against_retrieved_sources_and_redacts_pii() -> None:
    response = AgentResponse(
        answer="Email help@example.com for help [1]",
        citations=[_CITATION],
        citation_ids=[1],
    )
    checked = validate_agent_response(response, retrieved_citations=[_CITATION])
    assert checked.answer == "Email [REDACTED_EMAIL] for help [1]"
    assert checked.citations == [_CITATION]


def test_rejects_citation_that_was_not_retrieved() -> None:
    response = AgentResponse(
        answer="Policy details [1]", citations=[_CITATION], citation_ids=[1]
    )
    with pytest.raises(OutputSecurityError):
        validate_agent_response(response, retrieved_citations=[])


def test_rejects_empty_or_malformed_response() -> None:
    with pytest.raises(OutputSecurityError):
        validate_agent_response({"answer": "  "}, retrieved_citations=[])
    with pytest.raises(OutputSecurityError):
        validate_agent_response({"answer": None}, retrieved_citations=[])
