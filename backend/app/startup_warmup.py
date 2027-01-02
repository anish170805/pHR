"""Best-effort startup warmup for cold agent/security/RAG/MCP resources.

Runs as a background task during FastAPI lifespan so the first user request does
not pay process-startup work. Failures are logged by phase and never crash the
application; requests still perform their normal lazy initialization fallback.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)


def _warm_imports() -> None:
    import app.security.pipeline  # noqa: F401
    import langgraph_agent.graph  # noqa: F401


def _warm_guard() -> None:
    from app.security.nemo_injection import get_injection_guard

    get_injection_guard()


def _warm_rag() -> None:
    from rag.retrieval import warmup_retrieval

    warmup_retrieval()


async def _warm_mcp() -> None:
    from langgraph_agent.node_logics.mcp_execution import load_mcp_client_module

    module = load_mcp_client_module()
    await module.warmup_mcp_session()


async def _run_phase(name: str, phase: Callable[[], Awaitable[None]]) -> None:
    started = time.perf_counter()
    try:
        await phase()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - warmup must never break startup
        logger.warning(
            "startup_warmup stage=%s status=failed type=%s ms=%.1f",
            name,
            type(exc).__name__,
            (time.perf_counter() - started) * 1000.0,
        )
        return
    logger.info(
        "startup_warmup stage=%s status=ok ms=%.1f",
        name,
        (time.perf_counter() - started) * 1000.0,
    )


async def run_startup_warmup() -> None:
    """Warm graph, security guard, RAG, and persistent MCP session."""
    await _run_phase("imports", lambda: asyncio.to_thread(_warm_imports))
    await _run_phase("nemo_guard", lambda: asyncio.to_thread(_warm_guard))
    await _run_phase("rag", lambda: asyncio.to_thread(_warm_rag))
    await _run_phase("mcp", _warm_mcp)


async def shutdown_startup_resources() -> None:
    """Close warmed resources; safe to call even if warmup never ran."""
    try:
        from langgraph_agent.node_logics.mcp_execution import load_mcp_client_module

        module = load_mcp_client_module()
        await module.shutdown_mcp_session()
    except Exception as exc:  # noqa: BLE001 - shutdown must not mask exit
        logger.debug("MCP warmup shutdown failed: %s", type(exc).__name__)

    try:
        from rag.retrieval import close_retrieval_resources

        await asyncio.to_thread(close_retrieval_resources)
    except Exception as exc:  # noqa: BLE001 - shutdown must not mask exit
        logger.debug("RAG warmup shutdown failed: %s", type(exc).__name__)


def should_skip_startup_warmup() -> bool:
    """Skip external warmup side effects in tests/CI unless explicitly forced."""
    raw = os.getenv("PHR_DISABLE_STARTUP_WARMUP", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if os.getenv("PYTEST_CURRENT_TEST"):
        return True
    return "pytest" in sys.modules


__all__ = [
    "run_startup_warmup",
    "should_skip_startup_warmup",
    "shutdown_startup_resources",
]
