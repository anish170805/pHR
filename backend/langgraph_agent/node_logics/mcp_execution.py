"""MCP execution retry policy.

Retries are owned by the MCP execution node, not by the single-attempt MCP
client. Only transient failures (timeout / upstream/network error) are retried;
authorization denials, not-found, and invalid-argument errors are returned
immediately.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

MAX_NODE_ATTEMPTS = 3
DEFAULT_MAX_ATTEMPTS = MAX_NODE_ATTEMPTS
DEFAULT_BACKOFF_SECONDS = 0.25
TRANSIENT_ERROR_CODES = frozenset({"TIMEOUT", "UPSTREAM_ERROR"})

ToolCaller = Callable[..., Awaitable[dict[str, Any]]]
_client_loader: ToolCaller | None = None
_client_module: Any = None


def load_mcp_client_module() -> Any:
    """Load backend/mcp/client.py without colliding with the installed mcp SDK."""
    global _client_module
    if _client_module is not None:
        return _client_module
    client_path = Path(__file__).resolve().parents[2] / "mcp" / "client.py"
    spec = importlib.util.spec_from_file_location("phr_mcp_client", client_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load the MCP client module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _client_module = module
    return module


def _load_default_caller() -> ToolCaller:
    """Return the shared MCP client's ``call_tool`` entry point."""
    global _client_loader
    if _client_loader is not None:
        return _client_loader
    module = load_mcp_client_module()
    _client_loader = module.call_tool
    return _client_loader


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative number.") from exc
    if value < 0:
        raise ValueError(f"{name} must be a non-negative number.")
    return value


def _resolve_max_attempts(max_attempts: int | None) -> int:
    if max_attempts is None:
        return min(_env_int("MCP_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS), MAX_NODE_ATTEMPTS)
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be an integer >= 1.")
    return min(max_attempts, MAX_NODE_ATTEMPTS)


def _resolve_backoff(backoff_seconds: float | None) -> float:
    if backoff_seconds is None:
        return _env_float("MCP_RETRY_BACKOFF_SECONDS", DEFAULT_BACKOFF_SECONDS)
    if (
        isinstance(backoff_seconds, bool)
        or not isinstance(backoff_seconds, (int, float))
        or backoff_seconds < 0
    ):
        raise ValueError("backoff_seconds must be a non-negative number.")
    return float(backoff_seconds)


def _failed_result(tool: str, code: str) -> dict[str, Any]:
    return {"tool": tool, "ok": False, "data": None, "error_code": code}


async def execute_mcp_tool(
    employee_id: str,
    tool: str,
    args: dict | None = None,
    *,
    call: ToolCaller | None = None,
    timeout_seconds: float | None = None,
    max_attempts: int | None = None,
    backoff_seconds: float | None = None,
) -> dict[str, Any]:
    """Execute one authorized MCP tool with bounded transient retries."""
    caller = call or _load_default_caller()
    attempts = _resolve_max_attempts(max_attempts)
    backoff = _resolve_backoff(backoff_seconds)

    last_result: dict[str, Any] = _failed_result(tool, "UPSTREAM_ERROR")
    for attempt in range(1, attempts + 1):
        try:
            result = await caller(
                employee_id,
                tool,
                args,
                timeout_seconds=timeout_seconds,
            )
        except asyncio.TimeoutError:
            result = _failed_result(tool, "TIMEOUT")
        except Exception as exc:  # noqa: BLE001 - normalize transient transport errors
            logger.warning("MCP tool %s attempt %d failed: %s", tool, attempt, type(exc).__name__)
            result = _failed_result(tool, "UPSTREAM_ERROR")

        if not isinstance(result, dict):
            result = _failed_result(tool, "UPSTREAM_ERROR")
        last_result = result

        if result.get("ok"):
            return result
        error_code = result.get("error_code")
        if error_code not in TRANSIENT_ERROR_CODES:
            return result
        if attempt < attempts:
            logger.info(
                "Retrying MCP tool %s after transient %s (attempt %d/%d).",
                tool,
                error_code,
                attempt,
                attempts,
            )
            if backoff:
                await asyncio.sleep(backoff * attempt)
    return last_result


__all__ = [
    "DEFAULT_BACKOFF_SECONDS",
    "DEFAULT_MAX_ATTEMPTS",
    "MAX_NODE_ATTEMPTS",
    "TRANSIENT_ERROR_CODES",
    "execute_mcp_tool",
    "load_mcp_client_module",
]
