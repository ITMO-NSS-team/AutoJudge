"""Unified chat and Decisions model endpoint resolution and transport config."""

from __future__ import annotations

import math
import os
import ssl
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Self
from urllib.parse import urlsplit

import httpx
from openai import AsyncOpenAI
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_REASONING_EFFORT_VALUES = frozenset({"minimal", "low", "medium", "high"})
_DEFAULT_OPENCODE_SESSION_ID = f"autojudge-{uuid.uuid4().hex[:12]}"


def _parse_bool(raw: str | None, default: bool, name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _parse_int(raw: str | None, default: int, name: str, *, minimum: int = 1) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_http_url(url: str, name: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"{name} must be an HTTP(S) URL without embedded credentials")
    return url


def required_env(name: str, env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    value = (source.get(name) or "").strip()
    if not value:
        raise RuntimeError(f"Set {name} before running inference")
    return value


def opencode_base_url(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    base = (source.get("OPENCODE_BASE_URL") or "").strip().rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")].rstrip("/")
    if base:
        _validate_http_url(base, "OPENCODE_BASE_URL")
    return base


def omniroute_base_url(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    base = (source.get("OMNIROUTE_BASE_URL") or "").strip().rstrip("/")
    if base and not urlsplit(base).path.endswith("/v1"):
        return base + "/v1"
    return base


def openrouter_base_url(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    return (source.get("OPENROUTER_BASE_URL") or "").strip().rstrip("/")


def is_custom_chat_gateway(env: Mapping[str, str] | None = None) -> bool:
    return bool(opencode_base_url(env) or omniroute_base_url(env) or openrouter_base_url(env))


def meta_reasoning_effort(env: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if env is None else env
    raw = (source.get("META_AGENT_REASONING") or "").strip().lower()
    return raw if raw in _REASONING_EFFORT_VALUES else None


def meta_reasoning_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = (source.get("META_AGENT_REASONING") or "").strip().lower()
    return raw in _TRUE_VALUES or raw in _REASONING_EFFORT_VALUES


def chat_api_key(env: Mapping[str, str] | None = None) -> str:
    if opencode_base_url(env):
        return required_env("OPENCODE_API_KEY", env)
    if omniroute_base_url(env):
        return required_env("OMNIROUTE_API_KEY", env)
    return required_env("OPENROUTER_API_KEY", env)


def ssl_verify_context(verify_ssl: bool = True) -> ssl.SSLContext | bool:
    if not verify_ssl:
        return False
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


def model_http_client(*, verify_ssl: bool = True, timeout: float = 120.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        verify=ssl_verify_context(verify_ssl),
        timeout=httpx.Timeout(timeout, connect=15.0),
    )


def opencode_session_id(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    return (source.get("OPENCODE_SESSION_ID") or "").strip() or _DEFAULT_OPENCODE_SESSION_ID


def chat_model_profile(env: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    if opencode_base_url(env):
        return {
            "supports_json_schema_output": False,
            "supports_json_object_output": False,
            "default_structured_output_mode": "prompted",
        }
    return None


def chat_extra_settings(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    if opencode_base_url(env):
        return {
            "extra_headers": {
                "User-Agent": "autojudge/0.1.0",
                "x-opencode-session": opencode_session_id(env),
            }
        }
    effort = meta_reasoning_effort(env)
    if effort is not None:
        return {"extra_body": {"reasoning": {"effort": effort}}}
    if is_custom_chat_gateway(env) and not meta_reasoning_enabled(env):
        return {"extra_body": {"reasoning": {"enabled": False}}}
    return {}


def chat_provider(
    api_key: str, *, env: Mapping[str, str] | None = None, verify_ssl: bool = True
) -> OpenAIProvider | OpenRouterProvider:
    opencode_base = opencode_base_url(env)
    if opencode_base:
        client = AsyncOpenAI(
            base_url=opencode_base,
            api_key=api_key,
            default_headers={"x-opencode-session": opencode_session_id(env)},
            http_client=model_http_client(verify_ssl=verify_ssl),
        )
        return OpenAIProvider(openai_client=client)
    omni_base = omniroute_base_url(env)
    if omni_base:
        return OpenAIProvider(
            base_url=omni_base,
            api_key=api_key,
            http_client=model_http_client(verify_ssl=verify_ssl),
        )
    custom_base = openrouter_base_url(env)
    if custom_base:
        return OpenAIProvider(
            base_url=custom_base,
            api_key=api_key,
            http_client=model_http_client(verify_ssl=verify_ssl),
        )
    return OpenRouterProvider(api_key=api_key)


def redact_secret(text: str, secrets: Iterable[str | None]) -> str:
    """Replace any configured secret tokens in logs or error messages."""
    redacted = text
    for secret in secrets:
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


@dataclass(frozen=True)
class DecisionTransportConfig:
    """Immutable transport and capability configuration for Decisions calls."""

    endpoint: str
    api_key: str | None = None
    model: str = ""
    supports_choice: bool = True
    supports_noul: bool = True
    max_options: int = 255
    batch_size: int = 16
    max_request_bytes: int = 1_000_000
    batch_same_state: bool = True
    max_concurrent_requests: int = 4
    max_attempts: int = 3
    retry_delay_seconds: float = 0.5
    max_retry_delay_seconds: float = 120.0
    split_on_http_500: bool = False
    verify_ssl: bool = True
    max_state_chars: int = 1_000_000
    shortlist_per_window: int = 2

    def __post_init__(self) -> None:
        _validate_http_url(self.endpoint, "endpoint")
        if not self.model or not self.model.strip():
            raise ValueError("Decision model must be non-empty")
        if self.max_options < 2:
            raise ValueError("max_options must be at least 2")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_request_bytes < 1:
            raise ValueError("max_request_bytes must be positive")
        if self.max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if not math.isfinite(self.retry_delay_seconds) or self.retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must be finite and nonnegative")
        if not math.isfinite(self.max_retry_delay_seconds) or self.max_retry_delay_seconds < 0:
            raise ValueError("max_retry_delay_seconds must be finite and nonnegative")
        if self.max_state_chars < 1:
            raise ValueError("max_state_chars must be positive")
        if not 1 <= self.shortlist_per_window:
            raise ValueError("shortlist_per_window must be positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Self:
        source = os.environ if env is None else env

        def _get(name: str) -> str:
            return (source.get(name) or "").strip()

        generic_url = _get("DECISIONS_URL") or _get("JEV_DECISIONS_URL")
        openrouter_url = _get("OPENROUTER_DECISIONS_URL")
        omni_url = _get("OMNIROUTE_DECISIONS_URL")

        if generic_url:
            # Generic/Jev endpoints never fall back to OpenRouter/OmniRoute/OpenCode keys.
            endpoint = _validate_http_url(generic_url, "DECISIONS_URL")
            api_key: str | None = _get("DECISIONS_API_KEY") or _get("JEV_API_KEY") or None
        elif omni_url:
            if openrouter_url:
                raise ValueError(
                    "Set only one of OPENROUTER_DECISIONS_URL and OMNIROUTE_DECISIONS_URL"
                )
            omni_base = omniroute_base_url(source)
            if not omni_base:
                raise RuntimeError("Set OMNIROUTE_BASE_URL when using OMNIROUTE_DECISIONS_URL")
            endpoint = _validate_http_url(omni_url, "OMNIROUTE_DECISIONS_URL")
            gateway = urlsplit(omni_base)
            parsed = urlsplit(endpoint)
            if (parsed.scheme, parsed.hostname, parsed.port) != (
                gateway.scheme,
                gateway.hostname,
                gateway.port,
            ):
                raise ValueError(
                    "OMNIROUTE_DECISIONS_URL must use the same origin as OMNIROUTE_BASE_URL"
                )
            api_key = required_env("OMNIROUTE_API_KEY", source)
        elif openrouter_url:
            endpoint = _validate_http_url(openrouter_url, "OPENROUTER_DECISIONS_URL")
            api_key = required_env("OPENROUTER_API_KEY", source)
        else:
            raise RuntimeError(
                "Set DECISIONS_URL (or OMNIROUTE_DECISIONS_URL / OPENROUTER_DECISIONS_URL) "
                "before running Decisions inference"
            )

        model = _get("DECISIONS_MODEL") or _get("JEV_MODEL")
        if not model:
            raise RuntimeError("Set DECISIONS_MODEL before running Decisions inference")
        return cls(
            endpoint=endpoint,
            api_key=api_key,
            model=model,
            supports_choice=_parse_bool(
                source.get("DECISIONS_SUPPORTS_CHOICE"), True, "DECISIONS_SUPPORTS_CHOICE"
            ),
            supports_noul=_parse_bool(
                source.get("DECISIONS_SUPPORTS_NOUL"), True, "DECISIONS_SUPPORTS_NOUL"
            ),
            max_options=_parse_int(
                source.get("DECISIONS_MAX_OPTIONS"), 255, "DECISIONS_MAX_OPTIONS", minimum=2
            ),
            batch_size=_parse_int(source.get("DECISIONS_BATCH_SIZE"), 16, "DECISIONS_BATCH_SIZE"),
            max_request_bytes=_parse_int(
                source.get("DECISIONS_MAX_REQUEST_BYTES"), 1_000_000, "DECISIONS_MAX_REQUEST_BYTES"
            ),
            batch_same_state=_parse_bool(
                source.get("DECISIONS_BATCH_SAME_STATE"), True, "DECISIONS_BATCH_SAME_STATE"
            ),
            max_concurrent_requests=_parse_int(
                source.get("DECISIONS_MAX_CONCURRENT_REQUESTS"),
                4,
                "DECISIONS_MAX_CONCURRENT_REQUESTS",
            ),
            split_on_http_500=_parse_bool(
                source.get("DECISIONS_SPLIT_ON_HTTP_500"), False, "DECISIONS_SPLIT_ON_HTTP_500"
            ),
            verify_ssl=_parse_bool(
                source.get("DECISIONS_VERIFY_SSL"), True, "DECISIONS_VERIFY_SSL"
            ),
            max_state_chars=_parse_int(
                source.get("DECISIONS_MAX_STATE_CHARS"), 1_000_000, "DECISIONS_MAX_STATE_CHARS"
            ),
            shortlist_per_window=_parse_int(
                source.get("DECISIONS_SHORTLIST_PER_WINDOW"), 2, "DECISIONS_SHORTLIST_PER_WINDOW"
            ),
        )
