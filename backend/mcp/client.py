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


def _server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={**os.environ, "MCP_TRANSPORT": "stdio"},
    )


def _parse_result(tool: str, result: object) -> dict:
    if result.isError:  # schema validation failure
        return {"tool": tool, "ok": False, "data": None, "error_code": "INVALID_ARGUMENT"}
    return json.loads(result.content[0].text)


class _PersistentSession:
    """One stdio MCP subprocess owned by a single asyncio task.

    MCP's stdio client uses anyio cancel scopes, which must be entered and
    exited in the same task. All calls are serialized through this owner task.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._requests: asyncio.Queue = asyncio.Queue()
        self._ready: asyncio.Future[Exception | None] = self._loop.create_future()
        self._task = self._loop.create_task(self._run())

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def is_alive(self) -> bool:
        return not self._task.done()

    def _fail_pending(self, error: Exception) -> None:
        while True:
            try:
                request = self._requests.get_nowait()
            except asyncio.QueueEmpty:
                return
            if request is None:
                continue
            future = request[3]
            if not future.done():
                future.set_exception(error)

    async def _run(self) -> None:
        error: Exception | None = None
        try:
            async with stdio_client(_server_params()) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    if not self._ready.done():
                        self._ready.set_result(None)
                    while True:
                        request = await self._requests.get()
                        if request is None:
                            break
                        employee_id, tool, args, future = request
                        if future.done():
                            continue
                        try:
                            raw = await session.call_tool(
                                tool, args or {}, meta={"employee_id": employee_id}
                            )
                            payload = _parse_result(tool, raw)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001 - transport failure
                            if not future.done():
                                future.set_exception(exc)
                            raise
                        else:
                            if not future.done():
                                future.set_result(payload)
        except asyncio.CancelledError:
            error = RuntimeError("MCP session closed")
        except Exception as exc:  # noqa: BLE001 - transport/startup failure
            error = exc
            logger.warning("Persistent MCP session failed: %s", type(exc).__name__)
        finally:
            closed_error = error or RuntimeError("MCP session closed")
            if not self._ready.done():
                self._ready.set_result(closed_error)
            self._fail_pending(closed_error)

    async def wait_ready(self) -> None:
        error = await self._ready
        if error is not None:
            raise error

    async def call(
        self,
        employee_id: str,
        tool: str,
        args: dict | None = None,
    ) -> dict:
        if not self.is_alive():
            raise RuntimeError("MCP session is closed")
        future: asyncio.Future[dict] = self._loop.create_future()
        self._requests.put_nowait((employee_id, tool, args, future))
        if not self.is_alive() and not future.done():
            future.set_exception(RuntimeError("MCP session is closed"))
        try:
            return await future
        except asyncio.CancelledError:
            if not future.done():
                future.cancel()
            raise

    async def aclose(self, *, force: bool = False) -> None:
        if self._task.done():
            return
        if force:
            self._task.cancel()
        else:
            self._requests.put_nowait(None)
        try:
            await asyncio.wait_for(self._task, timeout=5.0)
        except asyncio.CancelledError:
            pass
        except asyncio.TimeoutError:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass


_session: _PersistentSession | None = None


def _get_session() -> _PersistentSession:
    global _session
    loop = asyncio.get_running_loop()
    if (
        _session is None
        or _session.loop is not loop
        or not _session.is_alive()
    ):
        _session = _PersistentSession()
    return _session


async def _reset_session(*, force: bool = False) -> None:
    global _session
    session = _session
    _session = None
    if session is not None and session.loop is asyncio.get_running_loop():
        await session.aclose(force=force)


async def _call_tool_once(
    employee_id: str,
    tool: str,
    args: dict | None = None,
) -> dict:
    session = _get_session()
    await session.wait_ready()
    return await session.call(employee_id, tool, args)


async def warmup_mcp_session(timeout_seconds: float | None = None) -> None:
    """Spawn the MCP subprocess and complete the initialize handshake."""
    timeout = _resolve_timeout(timeout_seconds)
    session = _get_session()
    try:
        await asyncio.wait_for(session.wait_ready(), timeout=timeout)
    except BaseException:
        await _reset_session(force=True)
        raise


async def shutdown_mcp_session() -> None:
    """Close the persistent MCP subprocess, if one is running."""
    await _reset_session()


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
        # A timed-out request may leave the stdio session out of sync; replace it.
        await _reset_session(force=True)
        logger.warning("MCP tool %s timed out after %.1fs", tool, timeout)
        return {"tool": tool, "ok": False, "data": None, "error_code": "TIMEOUT"}
    except Exception as exc:  # noqa: BLE001 - never leak transport/SQL details
        await _reset_session(force=True)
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
