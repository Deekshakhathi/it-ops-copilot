"""Verify that the API and deterministic assistant work without an LLM."""

from fastapi.testclient import TestClient

from src.main import app


def test_api_starts_and_chat_works_without_provider(monkeypatch):
    for name in (
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "none")

    with TestClient(app) as client:
        health = client.get("/")
        assert health.status_code == 200
        assert health.json()["copilot"]["llm_configured"] is False

        response = client.post(
            "/api/copilot/chat",
            json={"question": "How many tickets do we have?"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "fallback"
    assert "Ticket summary" in body["reply"]
    assert "total" in body["reply"].lower() or any(
        character.isdigit() for character in body["reply"]
    )
