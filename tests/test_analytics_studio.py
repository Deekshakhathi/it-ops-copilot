"""Tests for computed analytics aggregates and AI Analytics Studio API."""

import json
from datetime import datetime

from fastapi.testclient import TestClient

from frontend.analytics_page import CHART_DRAWERS
from src.api import analytics
from src.copilot import llm
from src.copilot.validation import ALLOWED_CHART_IDS
from src.main import app


def ticket_rows():
    return [
        {
            "ticket_id": "INC-201",
            "title": "Database connections saturated",
            "description": "Must not enter aggregate context.",
            "category": "Database",
            "priority": "Critical",
            "status": "Open",
            "assignee": "Alex",
            "created_at": datetime(2025, 1, 2, 10, 0, 0),
            "updated_at": datetime(2025, 1, 2, 10, 0, 0),
            "resolution_notes": None,
        },
        {
            "ticket_id": "INC-202",
            "title": "Database delay resolved",
            "description": "This description must not be sent either.",
            "category": "Database",
            "priority": "High",
            "status": "Resolved",
            "assignee": "Sam",
            "created_at": datetime(2025, 1, 3, 10, 0, 0),
            "updated_at": datetime(2025, 1, 3, 16, 0, 0),
            "resolution_notes": "Stored resolution text is not an aggregate.",
        },
        {
            "ticket_id": "INC-203",
            "title": "Network packet loss",
            "description": "Another raw description.",
            "category": "Network",
            "priority": "High",
            "status": "Closed",
            "assignee": "Alex",
            "created_at": datetime(2025, 2, 1, 9, 0, 0),
            "updated_at": datetime(2025, 2, 1, 12, 0, 0),
            "resolution_notes": "Another stored resolution.",
        },
    ]


def _valid_response():
    return json.dumps(
        {
            "title": "Ticket volume summary",
            "executive_summary": "Python computed three ticket records.",
            "key_findings": ["Database has one open critical ticket."],
            "recommendations": ["Review the open critical ticket."],
            "limitations": ["No SLA fields are available."],
            "chart_ids": ["priority", "monthly"],
        }
    )


def test_build_aggregates_match_small_ticket_fixture():
    aggregates = analytics.build_aggregates(ticket_rows())

    assert aggregates["data_scope"] == {
        "row_count": 3,
        "date_range": {
            "start": "2025-01-02T10:00:00",
            "end": "2025-02-01T09:00:00",
        },
        "missing_fields": {"resolution_notes": 1},
    }
    assert aggregates["volume"]["by_priority"] == {"Critical": 1, "High": 2}
    assert aggregates["volume"]["by_status"] == {
        "Closed": 1,
        "Open": 1,
        "Resolved": 1,
    }
    assert aggregates["volume"]["by_category"] == {"Database": 2, "Network": 1}
    assert aggregates["volume"]["by_month"] == {"2025-01": 2, "2025-02": 1}
    assert aggregates["resolution"] == {
        "resolved_count": 2,
        "unresolved_count": 1,
        "average_hours": 4.5,
        "average_hours_by_category": {"Database": 6.0, "Network": 3.0},
    }
    assert aggregates["assignee_workload"] == {"Alex": 2, "Sam": 1}
    assert aggregates["unresolved_critical_tickets"] == [
        {
            "ticket_id": "INC-201",
            "title": "Database connections saturated",
            "status": "Open",
            "assignee": "Alex",
        }
    ]
    assert "sla_data" not in aggregates
    assert "description" not in json.dumps(aggregates).lower()
    assert "resolution text" not in json.dumps(aggregates).lower()


def test_sla_values_are_included_only_when_schema_contains_sla_fields():
    tickets = ticket_rows()
    tickets[0]["sla_breached"] = True
    tickets[1]["sla_breached"] = False
    tickets[2]["sla_breached"] = None

    aggregates = analytics.build_aggregates(tickets)

    assert aggregates["sla_data"]["sla_breached"] == {
        "present_count": 2,
        "values": {"True": 1, "False": 1},
    }


def test_every_allowed_chart_has_a_ui_drawer():
    assert set(CHART_DRAWERS) == set(ALLOWED_CHART_IDS)
    assert all(callable(drawer) for drawer in CHART_DRAWERS.values())


def test_examples_endpoint_returns_example_prompts():
    with TestClient(app) as client:
        response = client.get("/api/analytics/examples")

    assert response.status_code == 200
    assert len(response.json()["examples"]) >= 3


def test_report_endpoint_returns_validated_report_and_aggregates(monkeypatch):
    monkeypatch.setattr(analytics, "_load_tickets", ticket_rows)
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: _valid_response())

    with TestClient(app) as client:
        response = client.post(
            "/api/analytics/report",
            json={"prompt": "Summarize ticket volume", "variant": "zero_shot"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["report"]["title"] == "Ticket volume summary"
    assert payload["chart_ids"] == ["priority", "monthly"]
    assert payload["used_fallback"] is False
    assert payload["aggregates_used"]["data_scope"]["row_count"] == 3


def test_report_endpoint_uses_deterministic_fallback_after_invalid_output(monkeypatch):
    monkeypatch.setattr(analytics, "_load_tickets", ticket_rows)
    replies = iter(["not JSON", "still not JSON"])
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: next(replies))

    with TestClient(app) as client:
        response = client.post(
            "/api/analytics/report",
            json={"prompt": "Summarize ticket volume"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["used_fallback"] is True
    assert payload["attempts"] == 2
    assert payload["report"]["limitations"] == [
        "Structured output failed validation."
    ]
    assert payload["report"]["executive_summary"] == "still not JSON"


def test_report_endpoint_without_configured_llm_returns_deterministic_report(monkeypatch):
    monkeypatch.setattr(analytics, "_load_tickets", ticket_rows)

    def raise_not_configured(*args, **kwargs):
        raise llm.LLMNotConfigured("provider is not configured")

    monkeypatch.setattr(llm, "chat", raise_not_configured)

    with TestClient(app) as client:
        response = client.post(
            "/api/analytics/report",
            json={"prompt": "Summarize ticket volume"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["used_fallback"] is True
    assert payload["attempts"] == 0
    assert "3 ticket records" in payload["report"]["executive_summary"]
    assert any("No SLA fields" in item for item in payload["report"]["limitations"])
