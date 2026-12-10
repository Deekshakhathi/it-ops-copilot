"""Tests for grounded Ticket AI retrieval and generation."""

import json
from datetime import datetime

import pytest

from src.copilot import llm, ticket_ai
from src.copilot.pii import mask_pii
from src.api import ticket_ai as ticket_ai_api
from src.main import app
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def clear_llm_config(monkeypatch):
    for key in (
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def _configured(monkeypatch):
    monkeypatch.setattr(
        llm,
        "get_llm_config",
        lambda: llm.LLMConfig(
            provider="openai",
            api_key="test-key",
            model="test-model",
            base_url="https://example.test",
        ),
    )
    monkeypatch.setattr(llm, "is_provider_configured", lambda config: True)


def _similar(ticket_id, **updates):
    result = {
        "ticket_id": ticket_id,
        "title": "Related incident",
        "category": "Database",
        "priority": "High",
        "status": "Resolved",
        "created_at": "2025-01-02T10:00:00",
        "distance": 0.1,
        "similarity_score": 0.9,
        "description": "Connection pool timeout reported by user@example.com.",
        "resolution_notes": "Restarted service and rotated password=secret123.",
    }
    result.update(updates)
    return result


def test_generated_answer_citations_are_limited_to_retrieved_ticket_ids(
    monkeypatch, make_ticket
):
    _configured(monkeypatch)
    target = make_ticket(
        title="Pool timeout",
        description="Database connections time out.",
    )
    retrieved = _similar("TST-777777")
    monkeypatch.setattr(
        ticket_ai,
        "retrieve_similar_tickets",
        lambda *args, **kwargs: [retrieved],
    )
    sent_messages = []

    def fake_chat(messages, temperature=0.2, json_mode=False):
        sent_messages.extend(messages)
        return "Past resolution in TST-777777 helped. (INC-999999) is unrelated."

    monkeypatch.setattr(llm, "chat", fake_chat)

    result = ticket_ai.generate_ticket_ai(target, "suggest_resolution")

    assert result["citations"] == ["TST-777777"]
    assert "TST-777777" in result["text"]
    assert "[unsupported citation removed]" in result["text"]
    prompt = json.dumps(sent_messages)
    assert "user@example.com" not in prompt
    assert "secret123" not in prompt


def test_weak_retrieval_returns_insufficient_evidence_without_llm(
    monkeypatch, make_ticket
):
    _configured(monkeypatch)
    target = make_ticket(title="Pool timeout", description="Timed out database pool.")
    monkeypatch.setattr(
        ticket_ai,
        "retrieve_similar_tickets",
        lambda *args, **kwargs: [_similar("TST-777778", distance=20, similarity_score=0.0476)],
    )

    def should_not_call(*args, **kwargs):
        raise AssertionError("Weak evidence must not be sent for generation.")

    monkeypatch.setattr(llm, "chat", should_not_call)

    result = ticket_ai.generate_ticket_ai(target, "suggest_resolution")

    assert "insufficient evidence" in result["text"]
    assert result["citations"] == []


def test_triage_rejects_category_outside_allowed_values(monkeypatch, make_ticket):
    _configured(monkeypatch)
    target = make_ticket(title="Unclear issue", description="User cannot access the service.")
    monkeypatch.setattr(ticket_ai, "retrieve_similar_tickets", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        llm,
        "chat",
        lambda *args, **kwargs: json.dumps(
            {
                "category": "Fraud",
                "priority": "High",
                "reason": "The target ticket is urgent.",
            }
        ),
    )

    with pytest.raises(ticket_ai.TicketAIGenerationError):
        ticket_ai.generate_ticket_ai(target, "suggest_triage")


def test_no_llm_returns_similar_tickets_only(monkeypatch, make_ticket):
    target = make_ticket(title="Pool timeout", description="Database pool is stuck.")
    retrieved = _similar("TST-777779")
    monkeypatch.setattr(
        ticket_ai,
        "retrieve_similar_tickets",
        lambda *args, **kwargs: [retrieved],
    )

    result = ticket_ai.generate_ticket_ai(target, "summary")

    assert result["generated"] is False
    assert "not configured" in result["message"]
    assert len(result["similar_tickets"]) == 1
    assert "text" not in result


def test_pii_masking_masks_contact_and_secret_values():
    masked = mask_pii(
        {
            "description": "Contact user@example.com at +1 (555) 123-4567",
            "notes": "api_key=abc123 date=2025-01-02 id=INC-12345678",
        }
    )

    assert "user@example.com" not in masked["description"]
    assert "123-4567" not in masked["description"]
    assert "abc123" not in masked["notes"]
    assert "2025-01-02" in masked["notes"]
    assert "INC-12345678" in masked["notes"]


def test_ticket_summary_endpoint_returns_no_llm_fallback(
    monkeypatch, make_ticket
):
    target = make_ticket(
        title="Pool timeout",
        description="Database pool is stuck.",
    )
    monkeypatch.setattr(ticket_ai_api, "_ticket_or_404", lambda ticket_id, db: target)
    monkeypatch.setattr(ticket_ai, "retrieve_similar_tickets", lambda *args, **kwargs: [])

    with TestClient(app) as client:
        response = client.post(f"/api/tickets/{target.ticket_id}/summary", json={})

    assert response.status_code == 200
    payload = response.json()
    assert payload["generated"] is False
    assert "not configured" in payload["message"]
    assert "text" not in payload


def test_similar_rag_endpoint_returns_scores_without_llm(monkeypatch):
    retrieved = _similar("TST-777780")
    monkeypatch.setattr(
        ticket_ai_api,
        "retrieve_similar_tickets",
        lambda *args, **kwargs: [retrieved],
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/rag/similar",
            json={"query": "Database connections time out"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["generated"] is False
    assert payload["similar_tickets"][0]["similarity_score"] == 0.9
    assert payload["explanation"] is None


def test_retriever_applies_chroma_and_sql_filters(db_session, make_ticket):
    session, _ = db_session
    database_ticket = make_ticket(
        category="Database",
        priority="High",
        created_at=datetime(2025, 1, 2),
    )
    network_ticket = make_ticket(
        category="Network",
        priority="High",
        created_at=datetime(2025, 1, 2),
    )

    class FakeCollection:
        def count(self):
            return 2

        def query(self, **kwargs):
            assert kwargs["where"] == {"category": "Database"}
            return {
                "ids": [[database_ticket.ticket_id, network_ticket.ticket_id]],
                "distances": [[0.25, 0.1]],
            }

    results = ticket_ai.retrieve_similar_tickets(
        "database connection issue",
        filters=ticket_ai.TicketAIFilters(category="Database"),
        session=session,
        target_collection=FakeCollection(),
    )

    result_by_id = {item["ticket_id"]: item for item in results}
    assert database_ticket.ticket_id in result_by_id
    assert network_ticket.ticket_id not in result_by_id
    assert result_by_id[database_ticket.ticket_id]["semantic_score"] == 0.8
    assert result_by_id[database_ticket.ticket_id]["similarity_score"] >= 0.35
