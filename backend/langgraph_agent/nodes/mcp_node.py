"""``mcp_execution`` graph node: pick one allowlisted tool, validate, execute.

The caller's identity always comes from state, never from the model. The MCP
server authorizes again on its side.
"""

import asyncio
import json
import logging
import re
import uuid
from datetime import date
from typing import Any, Literal

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from utils.config import get_mcp_selection_fallback_llm, get_mcp_selection_llm
from utils.timing import timed_stage

from utils.llm_errors import LLMCallError, invoke_llm_chain
from ..events import TOOL_EVENT, aemit_status
from ..node_logics.mcp_execution import execute_mcp_tool
from ..prompts import MCP_SYSTEM_PROMPT, ROUTER_USER_TEMPLATE
from ..models.states import AgentState

logger = logging.getLogger(__name__)
CONTEXT_MESSAGES = 6
_EMPLOYEE_ID_RE = re.compile(r"[A-Z0-9_-]{1,20}")

# Allowlist: tool name -> arguments the model may supply.
TOOL_ARGS: dict[str, tuple[str, ...]] = {
    "get_my_profile": (),
    "get_my_leave_balance": ("leave_type", "year"),
    "get_my_leave_history": ("limit",),
    "get_my_leave_request_status": ("request_id",),
    "get_employee_leave_balance": ("target_employee_id", "leave_type", "year"),
}

TOOL_PERMISSIONS: dict[str, str] = {
    "get_my_profile": "read_own_profile",
    "get_my_leave_balance": "read_own_leave",
    "get_my_leave_history": "read_own_leave",
    "get_my_leave_request_status": "read_own_leave",
    "get_employee_leave_balance": "read_employee_leave",
}


class ToolSelection(BaseModel):
    """Structured tool choice made by the model."""

    tool: Literal[
        "get_my_profile",
        "get_my_leave_balance",
        "get_my_leave_history",
        "get_my_leave_request_status",
        "get_employee_leave_balance",
        "unsupported",
    ]
    leave_type: Literal["earned", "casual", "sick"] | None = None
    year: int | None = None
    limit: int | None = None
    request_id: str | None = None
    target_employee_id: str | None = None


def _select_tool(state: AgentState, llm: Any) -> ToolSelection:
    if llm is not None:
        builders = [lambda: llm]
    else:
        builders = [
            (
                lambda build=build: build().with_structured_output(
                    ToolSelection, method="json_schema"
                )
            )
            for build in (get_mcp_selection_llm, get_mcp_selection_fallback_llm)
        ]
    messages = [
        SystemMessage(MCP_SYSTEM_PROMPT.format(today=date.today().isoformat())),
        HumanMessage(
            ROUTER_USER_TEMPLATE.format(
                conversation_context=json.dumps(
                    state["conversation_context"][-CONTEXT_MESSAGES:]
                ),
                user_message=state["user_message"],
            )
        ),
    ]
    return invoke_llm_chain(
        builders,
        messages,
        parse=ToolSelection.model_validate,
        label="MCP selection",
    )


def _conversation_text(state: AgentState) -> str:
    """Everything the selector saw; IDs in a tool call must come from here."""
    parts = [
        str(item.get("content", ""))
        for item in state["conversation_context"][-CONTEXT_MESSAGES:]
        if isinstance(item, dict)
    ]
    return "\n".join([*parts, state["user_message"]]).upper()


def _mentions(text: str, value: str) -> bool:
    """True if ``value`` appears as a whole ID, so E10 does not match E103."""
    pattern = rf"(?<![A-Z0-9_-]){re.escape(value.upper())}(?![A-Z0-9_-])"
    return re.search(pattern, text) is not None


def _build_call(
    selection: ToolSelection, caller_id: str, seen_text: str
) -> tuple[str, dict]:
    """Return (tool, args) with validated values. Raises ValueError."""
    tool = selection.tool
    target = (selection.target_employee_id or "").strip().upper()
    if tool == "get_employee_leave_balance" and target == caller_id.upper():
        tool = "get_my_leave_balance"  # asking about yourself by ID

    args: dict[str, Any] = {}
    for name in TOOL_ARGS[tool]:
        value = getattr(selection, name)
        if name == "target_employee_id":
            if not _EMPLOYEE_ID_RE.fullmatch(target) or not _mentions(seen_text, target):
                raise ValueError("invalid employee id")
            args["employee_id"] = target
        elif name == "request_id":
            args[name] = str(uuid.UUID(value or ""))
            if not _mentions(seen_text, args[name]):
                raise ValueError("request id not in conversation")
        elif value is not None:
            if name == "year" and not 2000 <= value <= 2100:
                raise ValueError("year out of range")
            if name == "limit" and not 1 <= value <= 50:
                raise ValueError("limit out of range")
            args[name] = value
    return tool, args


def _update(tool_call: dict | None, data: dict | None, error: str | None) -> dict:
    return {"tool_call": tool_call, "mcp_result": data, "mcp_error": error}


async def mcp_execution(
    state: AgentState,
    *,
    llm: Any = None,
    call: Any = None,
    config: RunnableConfig | None = None,
) -> dict:
    """Return ``tool_call``, ``mcp_result`` and ``mcp_error`` only."""
    await aemit_status("checking_records", config)
    try:
        with timed_stage("mcp_selection_llm"):
            selection = await asyncio.to_thread(_select_tool, state, llm)
    except (LLMCallError, ValueError):  # ValueError: LLM not configured
        return _update(None, None, "SELECTION_FAILED")

    if selection.tool == "unsupported":
        return _update(None, None, "UNSUPPORTED_REQUEST")

    try:
        tool, args = _build_call(
            selection, state["employee_id"], _conversation_text(state)
        )
    except ValueError:
        return _update(None, None, "INVALID_ARGUMENT")

    tool_call = {"tool": tool, "args": args}
    required_permission = TOOL_PERMISSIONS[tool]
    if required_permission not in state.get("permissions", []):
        return _update(tool_call, None, "FORBIDDEN")

    if config is not None:
        await adispatch_custom_event(
            TOOL_EVENT, {"tool": tool, "status": "started"}, config=config
        )
    try:
        with timed_stage("mcp_tool_execution"):
            result = await execute_mcp_tool(
                state["employee_id"], tool, args, call=call
            )
    except Exception as exc:  # noqa: BLE001 - preserve completion for graph fan-in
        logger.warning("MCP execution failed unexpectedly: %s", type(exc).__name__)
        if config is not None:
            await adispatch_custom_event(
                TOOL_EVENT, {"tool": tool, "status": "failed"}, config=config
            )
        return _update(tool_call, None, "UPSTREAM_ERROR")
    if config is not None:
        await adispatch_custom_event(
            TOOL_EVENT,
            {"tool": tool, "status": "completed" if result.get("ok") else "failed"},
            config=config,
        )
    if not result.get("ok"):
        return _update(tool_call, None, result.get("error_code") or "UPSTREAM_ERROR")
    return _update(tool_call, result.get("data"), None)


__all__ = ["TOOL_ARGS", "ToolSelection", "mcp_execution"]
