"""Environment-configured LLM providers implemented with the project's httpx dependency."""

import os
import logging
import time
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import httpx

from src.copilot import guardrails

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-haiku-latest"
REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 2
DEFAULT_MAX_TOKENS = 1800
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}
Provider = Literal["openai", "anthropic", "none"]
Message = Mapping[str, str]


class LLMNotConfigured(RuntimeError):
    """Raised when no supported language-model provider is configured."""


class LLMCallFailed(RuntimeError):
    """Raised when a configured language-model provider cannot return a reply."""


# Kept as an import-compatible alias for any downstream callers of the old API.
LLMUnavailableError = LLMCallFailed


@dataclass(frozen=True)
class LLMConfig:
    provider: Provider
    api_key: str = ""
    model: str = ""
    base_url: str = ""


def get_llm_config() -> LLMConfig:
    """Build the current provider configuration from environment variables."""
    configured = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    generic_key = os.getenv("LLM_API_KEY") or ""

    if configured in ("none", "disabled", "off", "false"):
        return LLMConfig(provider="none")

    if configured == "anthropic":
        return LLMConfig(
            provider="anthropic",
            api_key=os.getenv("ANTHROPIC_API_KEY") or generic_key,
            model=os.getenv("LLM_MODEL") or DEFAULT_ANTHROPIC_MODEL,
            base_url=(os.getenv("ANTHROPIC_BASE_URL") or "").strip()
            or DEFAULT_ANTHROPIC_BASE_URL,
        )

    if configured in ("openai", "ollama"):
        return LLMConfig(
            provider="openai",
            api_key=os.getenv("OPENAI_API_KEY") or generic_key,
            model=os.getenv("LLM_MODEL") or DEFAULT_OPENAI_MODEL,
            base_url=(os.getenv("LLM_BASE_URL") or "").strip()
            or (
                DEFAULT_OLLAMA_BASE_URL
                if configured == "ollama"
                else DEFAULT_OPENAI_BASE_URL
            ),
        )

    if os.getenv("ANTHROPIC_API_KEY"):
        return get_llm_config_from_provider("anthropic")
    if os.getenv("OPENAI_API_KEY"):
        return get_llm_config_from_provider("openai")
    return LLMConfig(provider="none")


def get_llm_config_from_provider(provider: str) -> LLMConfig:
    """Build config for a provider selected by automatic key detection."""
    if provider == "anthropic":
        return LLMConfig(
            provider="anthropic",
            api_key=os.getenv("ANTHROPIC_API_KEY") or "",
            model=os.getenv("LLM_MODEL") or DEFAULT_ANTHROPIC_MODEL,
            base_url=(os.getenv("ANTHROPIC_BASE_URL") or "").strip()
            or DEFAULT_ANTHROPIC_BASE_URL,
        )
    return LLMConfig(
        provider="openai",
        api_key=os.getenv("OPENAI_API_KEY") or "",
        model=os.getenv("LLM_MODEL") or DEFAULT_OPENAI_MODEL,
        base_url=(os.getenv("LLM_BASE_URL") or "").strip() or DEFAULT_OPENAI_BASE_URL,
    )


def is_provider_configured(config: LLMConfig) -> bool:
    if config.provider == "openai":
        return bool(config.api_key) or guardrails.is_local_provider(
            config.provider,
            config.base_url,
        )
    return config.provider == "anthropic" and bool(config.api_key)


def configuration_hint() -> str:
    """A user-facing explanation of how to enable AI responses."""
    return (
        "AI responses are unavailable because no language-model provider is "
        "configured. Set one of the following in your environment or in a "
        "`.env` file at the project root:\n"
        "- `OPENAI_API_KEY` (or `LLM_API_KEY`), optionally `LLM_MODEL` and "
        "`LLM_BASE_URL` for an OpenAI-compatible endpoint\n"
        "- `ANTHROPIC_API_KEY` (or `LLM_API_KEY`), optionally `LLM_MODEL` and "
        "`ANTHROPIC_BASE_URL`\n"
        "- `LLM_PROVIDER=openai|anthropic|ollama|none` to select a provider\n\n"
        "Until then, deterministic ticket queries remain available."
    )


def chat(
    messages: Sequence[Message],
    temperature: float = 0.2,
    json_mode: bool = False,
) -> str:
    """Send chat messages to the configured provider and return reply text."""
    config = get_llm_config()
    if not is_provider_configured(config):
        raise LLMNotConfigured(configuration_hint())
    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if not messages or any(
        not isinstance(message, Mapping)
        or not isinstance(message.get("role"), str)
        or not isinstance(message.get("content"), str)
        for message in messages
    ):
        raise ValueError("messages must contain role/content string pairs")

    started = time.monotonic()
    try:
        prepared = guardrails.prepare_messages(
            messages,
            config.provider,
            config.base_url,
        )
    except ValueError as exc:
        logging.getLogger(__name__).warning(
            "llm_call provider=%s model=%s latency_ms=%d validation=guard_rejected",
            config.provider,
            config.model,
            int((time.monotonic() - started) * 1000),
        )
        raise LLMCallFailed(str(exc)) from exc
    token_estimate = sum(len(message["content"]) for message in prepared) // 4
    try:
        if config.provider == "anthropic":
            result = _chat_anthropic(config, prepared, temperature, json_mode)
        else:
            result = _chat_openai(config, prepared, temperature, json_mode)
    except LLMCallFailed:
        logging.getLogger(__name__).warning(
            "llm_call provider=%s model=%s latency_ms=%d input_token_estimate=%d validation=provider_error",
            config.provider,
            config.model,
            int((time.monotonic() - started) * 1000),
            token_estimate,
        )
        raise
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        logging.getLogger(__name__).warning(
            "llm_call provider=%s model=%s latency_ms=%d input_token_estimate=%d validation=provider_error",
            config.provider,
            config.model,
            int((time.monotonic() - started) * 1000),
            token_estimate,
        )
        raise LLMCallFailed(
            f"The configured AI provider failed ({type(exc).__name__})."
        ) from exc
    logging.getLogger(__name__).info(
        "llm_call provider=%s model=%s latency_ms=%d input_token_estimate=%d validation=provider_success",
        config.provider,
        config.model,
        int((time.monotonic() - started) * 1000),
        token_estimate,
    )
    return result


def _request_json(url: str, headers: dict, payload: dict) -> dict:
    """POST JSON with bounded retries for transient network/provider failures."""
    last_error = None
    with httpx.Client(timeout=guardrails.request_timeout_seconds()) as client:
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if (
                    exc.response.status_code not in RETRYABLE_STATUS_CODES
                    or attempt == MAX_RETRIES
                ):
                    break
            except httpx.TransportError as exc:
                last_error = exc
                if attempt == MAX_RETRIES:
                    break
            if last_error is not None:
                time.sleep(min(0.25 * (2**attempt), 1.0))

    if isinstance(last_error, httpx.HTTPStatusError):
        status = last_error.response.status_code
        raise LLMCallFailed(
            f"The configured AI provider returned HTTP {status} after "
            f"{MAX_RETRIES + 1} attempt(s)."
        ) from last_error
    raise LLMCallFailed(
        f"The configured AI provider could not be reached after "
        f"{MAX_RETRIES + 1} attempt(s)."
    ) from last_error


def _chat_openai(
    config: LLMConfig,
    messages: Sequence[Message],
    temperature: float,
    json_mode: bool,
) -> str:
    url = f"{config.base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {config.api_key}"}
    headers = (
        {"Authorization": "Bearer " + config.api_key}
        if config.api_key
        else {}
    )
    payload = {
        "model": config.model,
        "messages": list(messages),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS") or DEFAULT_MAX_TOKENS),
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    data = _request_json(url, headers, payload)
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMCallFailed("The AI provider returned an unexpected response.") from exc
    if not isinstance(content, str):
        raise LLMCallFailed("The AI provider returned a non-text response.")
    return content


def _chat_anthropic(
    config: LLMConfig,
    messages: Sequence[Message],
    temperature: float,
    json_mode: bool,
) -> str:
    url = f"{config.base_url.rstrip('/')}/v1/messages"
    headers = {
        "x-api-key": config.api_key,
        "anthropic-version": "2023-06-01",
    }
    system_parts = [
        message["content"] for message in messages if message["role"] == "system"
    ]
    if json_mode:
        system_parts.append("Respond with valid JSON only, without markdown fences.")
    conversation = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message["role"] in ("user", "assistant")
    ]
    payload = {
        "model": config.model,
        "messages": conversation,
        "system": "\n\n".join(system_parts) or None,
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS") or DEFAULT_MAX_TOKENS),
        "temperature": temperature,
    }
    data = _request_json(url, headers, payload)
    try:
        parts = [
            block["text"]
            for block in data["content"]
            if block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
    except (KeyError, TypeError) as exc:
        raise LLMCallFailed("The AI provider returned an unexpected response.") from exc
    if not parts:
        raise LLMCallFailed("The AI provider returned no text content.")
    return "".join(parts)
