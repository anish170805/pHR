"""FastAPI entry point for pHR."""

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.auth.routes import router as auth_router
from app.chat.conversations import router as conversations_router
from app.chat.routes import router as chat_router
from app.startup_warmup import (
    run_startup_warmup,
    should_skip_startup_warmup,
    shutdown_startup_resources,
)
from app.voice.internal_routes import router as internal_router
from app.voice.routes import router as voice_router
from services.agent_service import get_session_store

logger = logging.getLogger(__name__)

_ERROR_MESSAGES = {
    "UNAUTHENTICATED": "Authentication required.",
    "FORBIDDEN": "Request could not be verified or is not authorized.",
    "NOT_FOUND": "Resource not found.",
    "VALIDATION_ERROR": "Request input is invalid.",
    "RATE_LIMITED": "Too many requests.",
    "UPSTREAM_UNAVAILABLE": "The requested service is temporarily unavailable.",
    "INTERNAL": "We could not safely complete this request.",
}
_STATUS_CODES = {
    401: "UNAUTHENTICATED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMITED",
    503: "UPSTREAM_UNAVAILABLE",
}


def _error_response(
    status_code: int,
    code: str,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = str(uuid4())
    safe_code = code if code in _ERROR_MESSAGES else "INTERNAL"
    response_headers = dict(headers or {})
    response_headers["X-Request-ID"] = request_id
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": safe_code,
                "message": _ERROR_MESSAGES[safe_code],
                "request_id": request_id,
            }
        },
        headers=response_headers,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warmup_task: asyncio.Task | None = None
    async with get_session_store().lifecycle():
        if not should_skip_startup_warmup():
            warmup_task = asyncio.create_task(
                run_startup_warmup(), name="phr-startup-warmup"
            )
        try:
            yield
        finally:
            if warmup_task is not None:
                if not warmup_task.done():
                    warmup_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await warmup_task
            await shutdown_startup_resources()


app = FastAPI(title="pHR API", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(voice_router)
app.include_router(internal_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    requested_code = detail.get("code")
    status_code = exc.status_code
    expected_code = _STATUS_CODES.get(status_code)
    code = expected_code or "INTERNAL"
    if (
        isinstance(requested_code, str)
        and requested_code in _ERROR_MESSAGES
        and (expected_code is None or requested_code == expected_code)
    ):
        code = requested_code
    if status_code >= 500 and code != "UPSTREAM_UNAVAILABLE":
        code = "INTERNAL"
    return _error_response(status_code, code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    _request: Request, _exc: RequestValidationError
) -> JSONResponse:
    return _error_response(422, "VALIDATION_ERROR")


@app.exception_handler(Exception)
async def unexpected_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    request_id = str(uuid4())
    logger.error(
        "Unhandled API error request_id=%s type=%s",
        request_id,
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL",
                "message": _ERROR_MESSAGES["INTERNAL"],
                "request_id": request_id,
            }
        },
        headers={"X-Request-ID": request_id},
    )
