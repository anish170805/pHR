"""Safe HTTP errors for unavailable agent providers."""

from fastapi import HTTPException, status


class AgentUnavailableError(HTTPException):
    """The agent could not complete because a required provider is unavailable."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "UPSTREAM_UNAVAILABLE",
                "message": "The assistant is temporarily unavailable. Please try again.",
            },
        )


__all__ = ["AgentUnavailableError"]
