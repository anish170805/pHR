"""Deterministic validation and PII redaction for agent responses."""

from __future__ import annotations

import re
from collections.abc import Iterable

from fastapi import HTTPException, status
from pydantic import ValidationError

from langgraph_agent.models.schema import AgentResponse, Citation

from .pii import redact_pii


class OutputSecurityError(HTTPException):
    """Safe 500 response when agent output fails a security check."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "INTERNAL",
                "message": "We could not safely complete this request.",
            },
        )


def _citation_key(citation: Citation) -> tuple[str, str, str, str]:
    return (
        citation.document_title,
        citation.document_id,
        citation.section_path,
        citation.version,
    )


def validate_agent_response(
    response: AgentResponse | dict,
    *,
    retrieved_citations: Iterable[Citation | dict],
) -> AgentResponse:
    """Validate shape, evidence-bounded citations, and redact structured PII."""
    try:
        validated = AgentResponse.model_validate(response)
        retrieved = [Citation.model_validate(citation) for citation in retrieved_citations]
    except (ValidationError, TypeError, ValueError):
        raise OutputSecurityError() from None

    available = {_citation_key(citation) for citation in retrieved}

    if not validated.answer.strip():
        raise OutputSecurityError()
    if any(_citation_key(citation) not in available for citation in validated.citations):
        raise OutputSecurityError()
    answer_source_ids = {
        int(match) for match in re.findall(r"\[(\d+)\]", validated.answer)
    }
    if (
        len(validated.citation_ids) != len(validated.citations)
        or len(set(validated.citation_ids)) != len(validated.citation_ids)
        or answer_source_ids != set(validated.citation_ids)
    ):
        raise OutputSecurityError()
    if any(
        source_id < 1
        or source_id > len(retrieved)
        or _citation_key(citation) != _citation_key(retrieved[source_id - 1])
        for source_id, citation in zip(validated.citation_ids, validated.citations)
    ):
        raise OutputSecurityError()

    return validated.model_copy(update={"answer": redact_pii(validated.answer)})


__all__ = ["OutputSecurityError", "validate_agent_response"]
