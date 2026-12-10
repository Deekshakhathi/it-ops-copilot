"""Tests for provider configuration, request formatting, and retry behavior."""

import json

import httpx
import pytest

from src.copilot import llm


@pytest.fixture(autouse=True)
def clear_provider_env(monkeypatch):
    for name in (
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_MAX_TOKENS",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def _mock_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    client_class = httpx.Client
    monkeypatch.setattr(
        llm.httpx,
        "Client",
        lambda **kwargs: client_class(transport=transport, **kwargs),
    )


def test_chat_uses_openai_compatible_endpoint_and_json_mode(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/openai")
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}]},
        )

    _mock_transport(monkeypatch, handler)
    answer = llm.chat(
        [{"role": "user", "content": "Return JSON"}],
        temperature=0.4,
        json_mode=True,
    )

    assert answer == '{"ok": true}'
    assert requests[0].url == "https://example.test/openai/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    payload = json.loads(requests[0].content)
    assert payload["temperature"] == 0.4
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["model"] == "test-model"


def test_chat_retries_transient_provider_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ready"}}]},
        )

    _mock_transport(monkeypatch, handler)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    assert llm.chat([{"role": "user", "content": "hello"}]) == "ready"
    assert len(attempts) == 2


def test_chat_does_not_retry_permanent_http_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(401)

    _mock_transport(monkeypatch, handler)
    with pytest.raises(llm.LLMCallFailed, match="HTTP 401"):
        llm.chat([{"role": "user", "content": "hello"}])
    assert len(attempts) == 1


def test_chat_requires_a_configured_provider():
    with pytest.raises(llm.LLMNotConfigured):
        llm.chat([{"role": "user", "content": "hello"}])


def test_ollama_local_provider_does_not_require_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = llm.get_llm_config()

    assert config.base_url == "http://localhost:11434"
    assert config.model == "qwen2.5"
    assert llm.is_provider_configured(config)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "local response"}}]},
        )

    _mock_transport(monkeypatch, handler)
    assert llm.chat([{"role": "user", "content": "hello"}]) == "local response"
    assert requests[0].url == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in requests[0].headers


def test_anthropic_json_mode_adds_json_instruction(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": '{"ok": true}'}]},
        )

    _mock_transport(monkeypatch, handler)
    answer = llm.chat(
        [{"role": "user", "content": "Return JSON"}],
        json_mode=True,
    )

    assert answer == '{"ok": true}'
    assert requests[0].url == "https://api.anthropic.com/v1/messages"
    payload = json.loads(requests[0].content)
    assert "Respond with valid JSON only" in payload["system"]
