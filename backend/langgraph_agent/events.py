"""Graph progress event names and emit helpers.

Nodes emit only fixed, public status stages. They never emit messages, prompts,
tool arguments, or routing reasons.
"""

from __future__ import annotations

from typing import Final, Literal

from langchain_core.callbacks.manager import (
    adispatch_custom_event,
    dispatch_custom_event,
)
from langchain_core.runnables import RunnableConfig

STATUS_EVENT: Final = "phr_status"
TOOL_EVENT: Final = "phr_tool_call"

AgentStage = Literal[
    "understanding",
    "searching_policies",
    "checking_records",
    "generating",
]
PUBLIC_STAGES: Final[frozenset[str]] = frozenset(
    {"understanding", "searching_policies", "checking_records", "generating"}
)


def emit_status(stage: AgentStage, config: RunnableConfig | None) -> None:
    """Emit a status stage from a synchronous graph node."""
    if config is not None:
        dispatch_custom_event(STATUS_EVENT, {"stage": stage}, config=config)


async def aemit_status(stage: AgentStage, config: RunnableConfig | None) -> None:
    """Emit a status stage from an async graph node."""
    if config is not None:
        await adispatch_custom_event(STATUS_EVENT, {"stage": stage}, config=config)


__all__ = [
    "AgentStage",
    "PUBLIC_STAGES",
    "STATUS_EVENT",
    "TOOL_EVENT",
    "aemit_status",
    "emit_status",
]
