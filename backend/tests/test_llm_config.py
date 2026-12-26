"""Per-call-site LLM configuration defaults and environment overrides."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from utils import config as llm_config  # noqa: E402

_ROLE_ENV_VARS = (
    "INJECTION_PROVIDER",
    "INJECTION_MODEL",
    "INJECTION_FALLBACK_PROVIDER",
    "INJECTION_FALLBACK_MODEL",
    "ROUTER_PROVIDER",
    "ROUTER_MODEL",
    "ROUTER_FALLBACK_PROVIDER",
    "ROUTER_FALLBACK_MODEL",
    "QUERY_REWRITE_PROVIDER",
    "QUERY_REWRITE_MODEL",
    "QUERY_REWRITE_FALLBACK_PROVIDER",
    "QUERY_REWRITE_FALLBACK_MODEL",
    "MCP_SELECTION_PROVIDER",
    "MCP_SELECTION_MODEL",
    "MCP_SELECTION_FALLBACK_PROVIDER",
    "MCP_SELECTION_FALLBACK_MODEL",
    "PRIMARY_LLM_PROVIDER",
    "PRIMARY_LLM_MODEL",
    "FALLBACK_LLM_PROVIDER",
    "FALLBACK_LLM_MODEL",
)


def test_default_call_site_chains(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(llm_config, "_ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setattr(llm_config, "load_dotenv", lambda *args, **kwargs: False)
    for name in _ROLE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    cfg = llm_config.load_llm_config()

    expected = {
        "injection": ("groq", "meta-llama/llama-prompt-guard-2-22m"),
        "injection_fallback": ("gemini", "gemini-3.5-flash"),
        "router": ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
        "router_fallback": ("gemini", "gemini-3.5-flash"),
        "query_rewrite": ("gemini", "gemini-3.5-flash"),
        "query_rewrite_fallback": ("groq", "openai/gpt-oss-20b"),
        "mcp_selection": ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
        "mcp_selection_fallback": ("gemini", "gemini-3.5-flash"),
        "primary": ("gemini", "gemini-3.5-flash"),
        "fallback": ("groq", "openai/gpt-oss-20b"),
    }
    for field, (provider, model) in expected.items():
        role = getattr(cfg, field)
        assert (role.provider, role.model) == (provider, model), field


def test_call_site_chains_can_be_overridden_from_environment(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(llm_config, "_ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setattr(llm_config, "load_dotenv", lambda *args, **kwargs: False)
    for name in _ROLE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for prefix in (
        "INJECTION",
        "ROUTER",
        "QUERY_REWRITE",
        "MCP_SELECTION",
    ):
        monkeypatch.setenv(f"{prefix}_PROVIDER", "groq")
        monkeypatch.setenv(f"{prefix}_MODEL", f"{prefix.lower()}-primary")
        monkeypatch.setenv(f"{prefix}_FALLBACK_PROVIDER", "gemini")
        monkeypatch.setenv(f"{prefix}_FALLBACK_MODEL", f"{prefix.lower()}-fallback")
    monkeypatch.setenv("PRIMARY_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("PRIMARY_LLM_MODEL", "answer-primary")
    monkeypatch.setenv("FALLBACK_LLM_PROVIDER", "groq")
    monkeypatch.setenv("FALLBACK_LLM_MODEL", "answer-fallback")

    cfg = llm_config.load_llm_config()

    assert (cfg.injection.provider, cfg.injection.model) == (
        "groq",
        "injection-primary",
    )
    assert (cfg.router.provider, cfg.router.model) == ("groq", "router-primary")
    assert (cfg.router_fallback.provider, cfg.router_fallback.model) == (
        "gemini",
        "router-fallback",
    )
    assert (cfg.query_rewrite.provider, cfg.query_rewrite.model) == (
        "groq",
        "query_rewrite-primary",
    )
    assert (cfg.mcp_selection.provider, cfg.mcp_selection.model) == (
        "groq",
        "mcp_selection-primary",
    )
    assert (cfg.primary.provider, cfg.primary.model) == ("gemini", "answer-primary")
    assert (cfg.fallback.provider, cfg.fallback.model) == ("groq", "answer-fallback")


def test_injection_default_model_only_applies_to_groq(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(llm_config, "_ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setattr(llm_config, "load_dotenv", lambda *args, **kwargs: False)
    for name in _ROLE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INJECTION_PROVIDER", "gemini")

    cfg = llm_config.load_llm_config()

    assert (cfg.injection.provider, cfg.injection.model) == (
        "gemini",
        "gemini-3.5-flash",
    )
