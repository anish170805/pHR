"""pHR MCP server: 5 read-only tools.

Trusted identity arrives in the request `_meta`, never as a tool argument.
Run: python backend/mcp/server.py
"""

import hmac
import logging
import os
import uuid
from datetime import date

from mcp.server.fastmcp import Context, FastMCP
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

import queries  # loads .env

log = logging.getLogger("phr.mcp")  # logs go to stderr; stdout belongs to stdio

LEAVE_ROLES = {"employee", "hr", "admin"}
LOOKUP_ROLES = {"hr", "admin"}
LEAVE_TYPES = {"earned", "casual", "sick"}
TRANSPORT = os.getenv("MCP_TRANSPORT", "stdio")

mcp = FastMCP(
    "phr",
    host=os.getenv("MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MCP_PORT", "8001")),
)


class ToolError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _identity(ctx: Context) -> str:
    meta = ctx.request_context.meta
    data = meta.model_dump() if meta else {}
    if TRANSPORT != "stdio":
        expected = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        given = str(data.get("service_token", ""))
        if not expected or not hmac.compare_digest(given.encode(), expected.encode()):
            raise ToolError("FORBIDDEN")
    employee_id = data.get("employee_id")
    # Local testing with MCP Inspector only
    if not employee_id and TRANSPORT == "stdio" and os.getenv("APP_ENV") == "development":
        employee_id = os.getenv("MCP_DEV_EMPLOYEE_ID")
    if not employee_id:
        raise ToolError("FORBIDDEN")
    return str(employee_id)


def _run(tool: str, ctx: Context, roles: set[str] | None, work) -> dict:
    """Authenticate, authorize, run, and return a controlled result."""
    try:
        with queries.session(_identity(ctx)) as (conn, caller):
            if not caller or (roles and caller["access_role"] not in roles):
                raise ToolError("FORBIDDEN")
            return {"tool": tool, "ok": True, "data": work(conn, caller), "error_code": None}
    except ToolError as exc:
        code = exc.code
    except Exception as exc:  # never return SQL or connection details
        log.error("%s failed: %s", tool, type(exc).__name__)
        # Only UPSTREAM_ERROR is retried: connection/database outages.
        transient = isinstance(
            exc, (OperationalError, PoolTimeoutError, ConnectionError)
        ) or (isinstance(exc, DBAPIError) and exc.connection_invalidated)
        code = "UPSTREAM_ERROR" if transient else "INTERNAL_ERROR"
    return {"tool": tool, "ok": False, "data": None, "error_code": code}


def _balance_args(leave_type: str | None, year: int | None) -> tuple[str | None, int]:
    if leave_type is not None:
        leave_type = leave_type.strip().lower()
        if leave_type not in LEAVE_TYPES:
            raise ToolError("INVALID_ARGUMENT")
    year = date.today().year if year is None else year
    if not 2000 <= year <= 2100:
        raise ToolError("INVALID_ARGUMENT")
    return leave_type, year


def _balances(conn, employee_id: str, leave_type: str | None, year: int | None) -> dict:
    leave_type, year = _balance_args(leave_type, year)
    return {
        "employee_id": employee_id,
        "year": year,
        "balances": queries.leave_balances(conn, employee_id, leave_type, year),
    }


@mcp.tool()
def get_my_profile(ctx: Context) -> dict:
    """Get the signed-in employee's own profile."""

    def work(conn, me):
        return {
            "employee_id": me["employee_id"],
            "full_name": me["full_name"],
            "department": me["department"],
            "job_title": me["job_title"],
            "manager_name": queries.employee_name(conn, me["manager_id"]),
            "role": me["access_role"],
        }

    return _run("get_my_profile", ctx, None, work)


@mcp.tool()
def get_my_leave_balance(
    ctx: Context, leave_type: str | None = None, year: int | None = None
) -> dict:
    """Get own leave balance. leave_type: earned, casual or sick. Default year: current."""
    return _run(
        "get_my_leave_balance", ctx, LEAVE_ROLES,
        lambda conn, me: _balances(conn, me["employee_id"], leave_type, year),
    )


@mcp.tool()
def get_my_leave_history(ctx: Context, limit: int = 10) -> dict:
    """List own leave requests, newest first (limit 1-50)."""

    def work(conn, me):
        if not 1 <= limit <= 50:
            raise ToolError("INVALID_ARGUMENT")
        return {"requests": queries.leave_history(conn, me["employee_id"], limit)}

    return _run("get_my_leave_history", ctx, LEAVE_ROLES, work)


@mcp.tool()
def get_my_leave_request_status(ctx: Context, request_id: str) -> dict:
    """Get the status of one of your own leave requests by its UUID."""

    def work(conn, me):
        try:
            rid = str(uuid.UUID(request_id))
        except ValueError:
            raise ToolError("INVALID_ARGUMENT") from None
        row = queries.leave_request(conn, me["employee_id"], rid)
        if not row:  # same answer for missing and not owned
            raise ToolError("NOT_FOUND")
        return row

    return _run("get_my_leave_request_status", ctx, LEAVE_ROLES, work)


@mcp.tool()
def get_employee_leave_balance(
    ctx: Context, employee_id: str, leave_type: str | None = None, year: int | None = None
) -> dict:
    """HR/Admin only: get another employee's leave balance."""

    def work(conn, me):
        target = employee_id.strip().upper()
        if queries.employee_name(conn, target) is None:
            raise ToolError("NOT_FOUND")
        return _balances(conn, target, leave_type, year)

    return _run("get_employee_leave_balance", ctx, LOOKUP_ROLES, work)


if __name__ == "__main__":
    mcp.run(transport=TRANSPORT)
