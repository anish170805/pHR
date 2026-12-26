"""Pydantic validation for user messages and conversation identifiers."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _max_message_length() -> int:
    load_dotenv(_PROJECT_ROOT / ".env", override=False)
    value = int(os.getenv("MAX_MESSAGE_LENGTH", "2000"))
    if value < 1:
        raise ValueError("MAX_MESSAGE_LENGTH must be at least 1.")
    return value


class InputValidationError(HTTPException):
    """Safe 422 response for invalid agent-turn input."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "VALIDATION_ERROR", "message": "Request input is invalid."},
        )


class AgentTurnRequest(BaseModel):
    """Validated input shared by text and voice agent entry points."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("message must contain non-whitespace text")
        if len(normalized) > _max_message_length():
            raise ValueError("message exceeds the configured maximum length")
        return normalized


def validate_agent_turn_request(message: str, conversation_id: str) -> AgentTurnRequest:
    try:
        return AgentTurnRequest(message=message, conversation_id=conversation_id)
    except ValidationError:
        raise InputValidationError() from None


__all__ = ["AgentTurnRequest", "InputValidationError", "validate_agent_turn_request"]
