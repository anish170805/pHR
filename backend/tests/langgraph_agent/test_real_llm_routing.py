"""Real ChatGroq tests mirroring the fake-LLM unit tests.

Valid routing and context-window tests call the real Groq API configured in .env.
Failure-injection cases use the real ChatGroq client pointed at a local HTTP stub,
because a real model cannot be forced to return specific HTTP errors or bad JSON.
No API keys are printed.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.node_logics import routing  # noqa: E402
from utils.llm_errors import (  # noqa: E402
    FailureKind,
    LLMCallError,
    classify_llm_error,
    invoke_llm,
)
from langgraph_agent.models.schema import RouteDecision  # noqa: E402


def _chat_completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "system_fingerprint": None,
        "x_groq": {"id": "req_test"},
    }


def _error_body(message: str) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": "test_error",
        }
    }


class _StubGroqServer:
    def __init__(self) -> None:
        self.responses: deque[tuple[int, dict[str, Any], float]] = deque()
        self.requests: list[dict[str, Any]] = []
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    parsed = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    parsed = {}
                owner.requests.append({"path": self.path, "body": parsed})
                if not owner.responses:
                    status, payload, delay = 500, _error_body("no response queued"), 0.0
                else:
                    status, payload, delay = owner.responses.popleft()
                if delay:
                    time.sleep(delay)
                data = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def log_message(self, format: str, *args: object) -> None:  # noqa: A003
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def enqueue_list(self, responses: list[tuple[int, dict[str, Any], float]]) -> None:
        self.responses.extend(responses)

    def enqueue_ok(self, routes: list[str], reason: str = "stub") -> None:
        content = json.dumps({"routes": routes, "reason": reason})
        self.enqueue_list([(200, _chat_completion(content), 0.0)])

    def enqueue_error(self, status: int, message: str = "stub error", delay: float = 0.0) -> None:
        self.enqueue_list([(status, _error_body(message), delay)])

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


@pytest.fixture
def stub_groq(monkeypatch):
    server = _StubGroqServer()
    monkeypatch.setenv("GROQ_API_KEY", "stub-test-key")
    monkeypatch.setenv("GROQ_BASE_URL", server.base_url)
    monkeypatch.setenv("ROUTER_PROVIDER", "groq")
    monkeypatch.setenv("ROUTER_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("ROUTER_FALLBACK_PROVIDER", "groq")
    monkeypatch.setenv("ROUTER_FALLBACK_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("ROUTER_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "10")
    monkeypatch.setenv("LLM_TEMPERATURE", "0")
    try:
        yield server
    finally:
        server.close()


def _state(user_message: str = "How many casual leaves do I have?") -> dict:
    return {"user_message": user_message, "conversation_context": []}


# --- Real Groq API tests -------------------------------------------------


def test_real_groq_valid_output_returns_routes_and_reason_only() -> None:
    result = routing.intent_router(_state())

    assert set(result) == {"routes", "routing_reason"}
    assert result["routes"] in (
        ["RAG"],
        ["MCP"],
        ["RAG", "MCP"],
        ["MCP", "RAG"],
        ["REJECT"],
        ["CLARIFY"],
    )
    assert result["routing_reason"].strip()


def test_real_groq_only_last_six_context_messages_sent(monkeypatch) -> None:
    captured: list[list[list[Any]]] = []

    class _CaptureHandler(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):  # noqa: ANN001
            captured.append(messages)

    real_get_router_llm = routing.get_router_llm

    def _get_with_capture():
        model = real_get_router_llm()
        model.callbacks = [_CaptureHandler()]
        return model

    monkeypatch.setattr(routing, "get_router_llm", _get_with_capture)

    context = [{"role": "user", "content": f"old-context-{index}"} for index in range(8)]
    result = routing.intent_router(
        {
            "user_message": "What about mine?",
            "conversation_context": context,
        }
    )

    assert set(result) == {"routes", "routing_reason"}
    assert captured, "real chat model call did not fire callbacks"
    human_messages = [
        message
        for call_messages in captured
        for batch in call_messages
        for message in (batch if isinstance(batch, list) else [batch])
        if isinstance(message, HumanMessage)
    ]
    assert human_messages
    sent = human_messages[0].content
    assert "old-context-0" not in sent
    assert "old-context-1" not in sent
    for index in range(2, 8):
        assert f"old-context-{index}" in sent


# --- Real ChatGroq client + local HTTP stub -----------------------------


def test_bad_output_then_good_succeeds_after_two_calls(stub_groq) -> None:
    stub_groq.enqueue_ok(["RAG", "REJECT"], "bad combination")
    stub_groq.enqueue_ok(["RAG"], "policy entitlement")

    result = routing.intent_router(_state())

    assert result == {"routes": ["RAG"], "routing_reason": "policy entitlement"}
    assert len(stub_groq.requests) == 2


def test_bad_output_twice_returns_empty_routes_validation_reason(stub_groq) -> None:
    stub_groq.enqueue_ok(["MCP", "CLARIFY"], "bad one")
    stub_groq.enqueue_ok(["RAG", "MCP", "REJECT"], "bad two")

    result = routing.intent_router(_state())

    assert result == {
        "routes": [],
        "routing_reason": routing.CONTROLLED_FAILURE_REASON,
    }
    assert "validation" in result["routing_reason"].lower()
    assert len(stub_groq.requests) == 2


@pytest.mark.parametrize("status", [429, 500])
def test_real_chatgroq_429_500_unavailable_exhausts_fallback(stub_groq, status) -> None:
    stub_groq.enqueue_error(status)
    stub_groq.enqueue_error(status)
    stub_groq.enqueue_error(status)

    result = routing.intent_router(_state())

    assert result == {
        "routes": [],
        "routing_reason": routing.UNAVAILABLE_REASON,
    }
    # Two primary attempts, then one attempt on the fallback model.
    assert len(stub_groq.requests) == 3


def test_real_chatgroq_429_uses_fallback_model(stub_groq) -> None:
    stub_groq.enqueue_error(429)
    stub_groq.enqueue_error(429)
    stub_groq.enqueue_ok(["RAG"], "fallback route")

    result = routing.intent_router(_state())

    assert result == {"routes": ["RAG"], "routing_reason": "fallback route"}
    assert len(stub_groq.requests) == 3


def test_real_chatgroq_timeout_unavailable_exhausts_fallback(
    stub_groq, monkeypatch
) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.05")
    stub_groq.enqueue_error(200, "ignored", delay=0.4)
    stub_groq.enqueue_error(200, "ignored", delay=0.4)
    stub_groq.enqueue_error(200, "ignored", delay=0.4)

    result = routing.intent_router(_state())

    assert result == {
        "routes": [],
        "routing_reason": routing.UNAVAILABLE_REASON,
    }
    assert len(stub_groq.requests) == 3


@pytest.mark.parametrize("status", [401, 403, 404])
def test_real_chatgroq_auth_not_found_falls_back_to_second_model(
    stub_groq, status
) -> None:
    stub_groq.enqueue_error(status)
    stub_groq.enqueue_ok(["CLARIFY"], "fallback route")

    result = routing.intent_router(_state())

    assert result == {"routes": ["CLARIFY"], "routing_reason": "fallback route"}
    assert len(stub_groq.requests) == 2


def test_real_chatgroq_400_then_good_succeeds(stub_groq) -> None:
    stub_groq.enqueue_error(400, "invalid json")
    stub_groq.enqueue_ok(["CLARIFY"], "ambiguous request")

    result = routing.intent_router(_state())

    assert result == {"routes": ["CLARIFY"], "routing_reason": "ambiguous request"}
    assert len(stub_groq.requests) == 2


def test_type_error_is_raised(stub_groq, monkeypatch) -> None:
    class _RaisingHandler(BaseCallbackHandler):
        raise_error = True

        def on_chat_model_start(self, serialized, messages, **kwargs):  # noqa: ANN001
            raise TypeError("programming bug")

    real_get_router_llm = routing.get_router_llm

    def _get_with_raising_callback():
        model = real_get_router_llm()
        model.callbacks = [_RaisingHandler()]
        return model

    monkeypatch.setattr(routing, "get_router_llm", _get_with_raising_callback)

    with pytest.raises(TypeError):
        routing.intent_router(_state())
    assert len(stub_groq.requests) == 0


# --- llm_errors with real ChatGroq exceptions ---------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, FailureKind.MISCONFIGURED),
        (403, FailureKind.MISCONFIGURED),
        (404, FailureKind.MISCONFIGURED),
        (400, FailureKind.BAD_OUTPUT),
        (422, FailureKind.BAD_OUTPUT),
        (429, FailureKind.UNAVAILABLE),
        (500, FailureKind.UNAVAILABLE),
    ],
)
def test_real_chatgroq_classifies_sdk_status_and_cause(
    stub_groq, status, expected
) -> None:
    from langchain_core.messages import HumanMessage as _HumanMessage

    stub_groq.enqueue_error(status)
    model = routing.get_router_llm()
    with pytest.raises(Exception) as exc_info:
        model.invoke([_HumanMessage("hi")])
    actual_error = exc_info.value

    assert classify_llm_error(actual_error) is expected

    wrapper = RuntimeError("outer")
    wrapper.__cause__ = actual_error
    assert classify_llm_error(wrapper) is expected


def test_real_chatgroq_logs_never_contain_exception_message_text(
    stub_groq, caplog
) -> None:
    secret = "SECRET_PROVIDER_MESSAGE sk-key-12345"
    stub_groq.enqueue_error(429, secret)
    model = routing.get_router_llm()

    caplog.set_level(logging.WARNING, logger="utils.llm_errors")
    with pytest.raises(LLMCallError) as exc_info:
        invoke_llm(model, [HumanMessage("hi")], attempts=1, label="Router")

    assert secret not in caplog.text
    assert "sk-key-12345" not in caplog.text
    assert secret not in str(exc_info.value)
    assert "sk-key-12345" not in str(exc_info.value)
    assert exc_info.value.kind is FailureKind.UNAVAILABLE
    assert "Router attempt 1/1 failed:" in caplog.text
    assert "(unavailable)" in caplog.text
