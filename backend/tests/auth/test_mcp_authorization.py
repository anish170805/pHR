from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
_MCP_DIR = _BACKEND / "mcp"
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

_SPEC = importlib.util.spec_from_file_location(
    "phr_server_auth_test", _MCP_DIR / "server.py"
)
assert _SPEC is not None and _SPEC.loader is not None
server = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(server)


class Meta:
    def __init__(self, values: dict[str, str]):
        self.values = values

    def model_dump(self) -> dict[str, str]:
        return dict(self.values)


class Context:
    def __init__(self, values: dict[str, str]):
        self.request_context = type("RequestContext", (), {"meta": Meta(values)})()


def test_mcp_uses_db_role_instead_of_forged_frontend_role(monkeypatch) -> None:
    seen_employee_ids: list[str] = []
    work_calls: list[str] = []

    @contextmanager
    def fake_session(employee_id: str):
        seen_employee_ids.append(employee_id)
        yield object(), {
            "employee_id": employee_id,
            "access_role": "employee",  # role resolved from PostgreSQL
        }

    monkeypatch.setattr(server, "TRANSPORT", "streamable-http")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "trusted-backend-secret")
    monkeypatch.setattr(server.queries, "session", fake_session)
    monkeypatch.setattr(
        server.queries,
        "employee_name",
        lambda *_args: work_calls.append("lookup") or "Target Employee",
    )

    result = server.get_employee_leave_balance(
        Context(
            {
                "employee_id": "E102",
                "role": "admin",  # ignored: MCP does not trust supplied roles
                "service_token": "trusted-backend-secret",
            }
        ),
        employee_id="E103",
    )

    assert result["ok"] is False
    assert result["error_code"] == "FORBIDDEN"
    assert seen_employee_ids == ["E102"]
    assert work_calls == []


def test_mcp_rejects_requests_without_internal_service_auth(monkeypatch) -> None:
    calls: list[str] = []

    @contextmanager
    def unexpected_session(employee_id: str):
        calls.append(employee_id)
        yield object(), {"employee_id": employee_id, "access_role": "admin"}

    monkeypatch.setattr(server, "TRANSPORT", "streamable-http")
    monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "trusted-backend-secret")
    monkeypatch.setattr(server.queries, "session", unexpected_session)

    result = server.get_employee_leave_balance(
        Context({"employee_id": "E102", "service_token": "wrong-token"}),
        employee_id="E103",
    )

    assert result["ok"] is False
    assert result["error_code"] == "FORBIDDEN"
    assert calls == []
