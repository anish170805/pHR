"""Trusted client wrapper. The backend passes employee_id from the verified JWT.

Manual test: python backend/mcp/client.py E102
"""

import asyncio
import json
import logging
import math
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("server.py")
DEFAULT_TIMEOUT_SECONDS = 15.0

logger = logging.getLogger(__name__)


def _resolve_timeout(timeout_seconds: float | None) -> float:
    raw: object = timeout_seconds
    if raw is None:
        env_value = os.getenv("MCP_TIMEOUT_SECONDS", "").strip()
        if env_value:
            try:
                raw = float(env_value)
            except ValueError as exc:
                raise ValueError("MCP_TIMEOUT_SECONDS must be a positive number.") from exc
        else:
            raw = DEFAULT_TIMEOUT_SECONDS
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(float(raw))
        or float(raw) <= 0
    ):
        raise ValueError("MCP timeout must be a finite number greater than 0.")
    return float(raw)


async def _call_tool_once(
    employee_id: str,
    tool: str,
    args: dict | None = None,
) -> dict:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={**os.environ, "MCP_TRANSPORT": "stdio"},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                tool, args or {}, meta={"employee_id": employee_id}
            )
    if result.isError:  # schema validation failure
        return {"tool": tool, "ok": False, "data": None, "error_code": "INVALID_ARGUMENT"}
    return json.loads(result.content[0].text)


async def call_tool(
    employee_id: str,
    tool: str,
    args: dict | None = None,
    *,
    timeout_seconds: float | None = None,
) -> dict:
    """Run one tool over stdio with a bounded timeout.

    `args` come from the model, `employee_id` never does. Retries belong to the
    MCP execution node, not this single-attempt client.
    """
    try:
        timeout = _resolve_timeout(timeout_seconds)
    except ValueError as exc:
        logger.error("Invalid MCP timeout configuration: %s", exc)
        return {"tool": tool, "ok": False, "data": None, "error_code": "INTERNAL_ERROR"}

    try:
        return await asyncio.wait_for(
            _call_tool_once(employee_id, tool, args),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning("MCP tool %s timed out after %.1fs", tool, timeout)
        return {"tool": tool, "ok": False, "data": None, "error_code": "TIMEOUT"}
    except Exception as exc:  # noqa: BLE001 - never leak transport/SQL details
        logger.warning("MCP tool %s failed: %s", tool, type(exc).__name__)
        return {"tool": tool, "ok": False, "data": None, "error_code": "UPSTREAM_ERROR"}


async def main(employee_id: str) -> None:
    for tool, args in (
        ("get_my_profile", {}),
        ("get_my_leave_balance", {}),
        ("get_my_leave_history", {"limit": 3}),
        ("get_employee_leave_balance", {"employee_id": "E103"}),
    ):
        print(json.dumps(await call_tool(employee_id, tool, args), indent=2))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "E102"))
