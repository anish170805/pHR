"""LLM provider configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

Provider = Literal["groq", "gemini", "nvidia"]

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class LLMConfigError(ValueError):
    """Raised when an LLM cannot be configured from the supplied settings."""


class ProviderDefaults(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    base_url: str | None = None


PROVIDER_DEFAULTS: dict[Provider, ProviderDefaults] = {
    "groq": ProviderDefaults(
        model="openai/gpt-oss-20b",
        base_url="https://api.groq.com",
    ),
    "gemini": ProviderDefaults(model="gemini-3.5-flash"),
    "nvidia": ProviderDefaults(
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        base_url="https://integrate.api.nvidia.com/v1",
    ),
}

_PROVIDER_ALIASES = {
    "groq": "groq",
    "gemini": "gemini",
    "google": "gemini",
    "nvidia": "nvidia",
    "nim": "nvidia",
    "nvdio": "nvidia",
}


def normalize_provider(value: str) -> Provider:
    normalized = value.strip().lower()
    provider = _PROVIDER_ALIASES.get(normalized)
    if provider is None:
        allowed = ", ".join(PROVIDER_DEFAULTS)
        raise ValueError(
            f"Unsupported LLM provider {value!r}; expected one of: {allowed}"
        )
    return provider  # type: ignore[return-value]


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw else default


def _provider_api_key(provider: Provider) -> str:
    if provider == "groq":
        return _env("GROQ_API_KEY")
    if provider == "gemini":
        return _env("GOOGLE_API_KEY") or _env("GEMINI_API_KEY")
    return _env("NVIDIA_API_KEY") or _env("NIM_API_KEY")


def _provider_base_url(provider: Provider) -> str | None:
    if provider == "groq":
        return _env("GROQ_BASE_URL") or PROVIDER_DEFAULTS[provider].base_url
    if provider == "nvidia":
        return (
            _env("NVIDIA_BASE_URL")
            or _env("NIM_BASE_URL")
            or PROVIDER_DEFAULTS[provider].base_url
        )
    return PROVIDER_DEFAULTS[provider].base_url


class LLMConfig(BaseModel):
    """Connection and tuning settings for one LLM role."""

    model_config = ConfigDict(frozen=True)

    provider: Provider
    model: str
    api_key: str = ""
    base_url: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    # Retries are owned by langgraph_agent.llm_errors.invoke_llm.
    max_retries: int = Field(default=0, ge=0, le=0)

    @field_validator("provider", mode="before")
    @classmethod
    def validate_provider(cls, value: str) -> Provider:
        return normalize_provider(value)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model must not be empty")
        return value.strip()


class AgentLLMConfig(BaseModel):
    """Role-specific LLM configurations for the shared agent."""

    model_config = ConfigDict(frozen=True)

    injection: LLMConfig
    injection_fallback: LLMConfig
    router: LLMConfig
    router_fallback: LLMConfig
    query_rewrite: LLMConfig
    query_rewrite_fallback: LLMConfig
    mcp_selection: LLMConfig
    mcp_selection_fallback: LLMConfig
    primary: LLMConfig
    fallback: LLMConfig


def _build_role_config(
    *,
    provider_env: str,
    model_env: str,
    default_provider: Provider,
    default_model: str | None = None,
    api_key_override_env: str | None = None,
) -> LLMConfig:
    provider = normalize_provider(_env(provider_env) or default_provider)
    fallback_model = (
        default_model
        if default_model is not None and provider == default_provider
        else PROVIDER_DEFAULTS[provider].model
    )
    model = _env(model_env) or fallback_model
    api_key = _provider_api_key(provider)
    if api_key_override_env and _env(api_key_override_env):
        api_key = _env(api_key_override_env)

    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=_provider_base_url(provider),
        temperature=_env_float("LLM_TEMPERATURE", 0.0),
        timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 60.0),
        max_retries=0,
    )


def load_llm_config() -> AgentLLMConfig:
    """Read provider/model settings from the environment and root ``.env``."""
    if _ENV_PATH.is_file():
        load_dotenv(dotenv_path=_ENV_PATH, override=False)
    else:
        load_dotenv(override=False)

    return AgentLLMConfig(
        injection=_build_role_config(
            provider_env="INJECTION_PROVIDER",
            model_env="INJECTION_MODEL",
            default_provider="groq",
            default_model="meta-llama/llama-prompt-guard-2-22m",
        ),
        injection_fallback=_build_role_config(
            provider_env="INJECTION_FALLBACK_PROVIDER",
            model_env="INJECTION_FALLBACK_MODEL",
            default_provider="gemini",
            api_key_override_env="INJECTION_FALLBACK_LLM_API_KEY",
        ),
        router=_build_role_config(
            provider_env="ROUTER_PROVIDER",
            model_env="ROUTER_MODEL",
            default_provider="nvidia",
        ),
        router_fallback=_build_role_config(
            provider_env="ROUTER_FALLBACK_PROVIDER",
            model_env="ROUTER_FALLBACK_MODEL",
            default_provider="gemini",
            api_key_override_env="ROUTER_FALLBACK_LLM_API_KEY",
        ),
        query_rewrite=_build_role_config(
            provider_env="QUERY_REWRITE_PROVIDER",
            model_env="QUERY_REWRITE_MODEL",
            default_provider="gemini",
        ),
        query_rewrite_fallback=_build_role_config(
            provider_env="QUERY_REWRITE_FALLBACK_PROVIDER",
            model_env="QUERY_REWRITE_FALLBACK_MODEL",
            default_provider="groq",
            api_key_override_env="QUERY_REWRITE_FALLBACK_LLM_API_KEY",
        ),
        mcp_selection=_build_role_config(
            provider_env="MCP_SELECTION_PROVIDER",
            model_env="MCP_SELECTION_MODEL",
            default_provider="nvidia",
        ),
        mcp_selection_fallback=_build_role_config(
            provider_env="MCP_SELECTION_FALLBACK_PROVIDER",
            model_env="MCP_SELECTION_FALLBACK_MODEL",
            default_provider="gemini",
            api_key_override_env="MCP_SELECTION_FALLBACK_LLM_API_KEY",
        ),
        primary=_build_role_config(
            provider_env="PRIMARY_LLM_PROVIDER",
            model_env="PRIMARY_LLM_MODEL",
            default_provider="gemini",
        ),
        fallback=_build_role_config(
            provider_env="FALLBACK_LLM_PROVIDER",
            model_env="FALLBACK_LLM_MODEL",
            default_provider="groq",
            api_key_override_env="FALLBACK_LLM_API_KEY",
        ),
    )


@dataclass(frozen=True)
class AgentLLMs:
    """Configured LangChain chat models for each agent role."""

    injection: "BaseChatModel"
    injection_fallback: "BaseChatModel"
    router: "BaseChatModel"
    router_fallback: "BaseChatModel"
    query_rewrite: "BaseChatModel"
    query_rewrite_fallback: "BaseChatModel"
    mcp_selection: "BaseChatModel"
    mcp_selection_fallback: "BaseChatModel"
    primary: "BaseChatModel"
    fallback: "BaseChatModel"


def build_chat_model(config: LLMConfig) -> "BaseChatModel":
    """Instantiate the LangChain chat model for ``config.provider``."""
    if not config.api_key:
        raise LLMConfigError(
            f"Missing API key for LLM provider '{config.provider}'. "
            "Set the provider API key in the environment or .env file."
        )

    if config.provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=config.temperature,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )

    if config.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatGoogleGenerativeAI(
            model=config.model,
            api_key=config.api_key,
            temperature=config.temperature,
            request_timeout=config.timeout_seconds,
            retries=config.max_retries,
            **kwargs,
        )

    if config.provider == "nvidia":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=config.temperature,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )

    raise LLMConfigError(f"Unsupported LLM provider: {config.provider!r}")


def configure_llms(config: AgentLLMConfig | None = None) -> AgentLLMs:
    """Build all per-role primary and fallback chat models."""
    resolved = config or load_llm_config()
    return AgentLLMs(
        injection=build_chat_model(resolved.injection),
        injection_fallback=build_chat_model(resolved.injection_fallback),
        router=build_chat_model(resolved.router),
        router_fallback=build_chat_model(resolved.router_fallback),
        query_rewrite=build_chat_model(resolved.query_rewrite),
        query_rewrite_fallback=build_chat_model(resolved.query_rewrite_fallback),
        mcp_selection=build_chat_model(resolved.mcp_selection),
        mcp_selection_fallback=build_chat_model(resolved.mcp_selection_fallback),
        primary=build_chat_model(resolved.primary),
        fallback=build_chat_model(resolved.fallback),
    )


def get_injection_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.injection)


def get_injection_fallback_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.injection_fallback)


def get_router_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.router)


def get_router_fallback_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.router_fallback)


def get_query_rewrite_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.query_rewrite)


def get_query_rewrite_fallback_llm(
    config: AgentLLMConfig | None = None,
) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.query_rewrite_fallback)


def get_mcp_selection_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.mcp_selection)


def get_mcp_selection_fallback_llm(
    config: AgentLLMConfig | None = None,
) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.mcp_selection_fallback)


def get_primary_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.primary)


def get_fallback_llm(config: AgentLLMConfig | None = None) -> "BaseChatModel":
    resolved = config or load_llm_config()
    return build_chat_model(resolved.fallback)


__all__ = [
    "AgentLLMConfig",
    "AgentLLMs",
    "LLMConfig",
    "LLMConfigError",
    "PROVIDER_DEFAULTS",
    "Provider",
    "ProviderDefaults",
    "build_chat_model",
    "configure_llms",
    "get_fallback_llm",
    "get_injection_fallback_llm",
    "get_injection_llm",
    "get_mcp_selection_fallback_llm",
    "get_mcp_selection_llm",
    "get_primary_llm",
    "get_query_rewrite_fallback_llm",
    "get_query_rewrite_llm",
    "get_router_fallback_llm",
    "get_router_llm",
    "load_llm_config",
    "normalize_provider",
]
