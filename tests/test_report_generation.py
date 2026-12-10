"""Tests for prompt variants and validated analytics report generation."""

import json

import pytest

from src.copilot import report
from src.copilot.prompts import build_messages
from src.copilot.validation import ALLOWED_CHART_IDS


CHART_DATA = {
    "priority": [{"label": "High", "value": 3}],
    "status": [{"label": "Open", "value": 2}],
    "category": [{"label": "Network", "value": 1}],
}
AGGREGATES = {
    "total_tickets": 10,
    "priority_counts": {"High": 3},
    "charts": CHART_DATA,
    "available_chart_ids": sorted(ALLOWED_CHART_IDS),
    "ticket_description": "This raw description must never be sent.",
}


def _report(**updates):
    payload = {
        "title": "Ticket overview",
        "executive_summary": "Python aggregates show 10 tickets.",
        "key_findings": ["Three tickets are High priority."],
        "recommendations": ["Review the High-priority queue."],
        "limitations": ["The dataset has no SLA targets."],
        "chart_ids": ["priority", "status"],
    }
    payload.update(updates)
    return json.dumps(payload)


def _mock_responses(monkeypatch, *responses):
    calls = []
    pending = iter(responses)

    def fake_chat(messages, temperature=0.2, json_mode=False):
        calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "json_mode": json_mode,
            }
        )
        return next(pending)

    monkeypatch.setattr(report.llm, "chat", fake_chat)
    return calls


@pytest.mark.parametrize(
    "raw",
    [
        _report(),
        f"```json\n{_report()}\n```",
        f"Here is the report:\n{_report()}\nEnd of report.",
    ],
)
def test_valid_json_and_wrapped_json_are_accepted(monkeypatch, raw):
    _mock_responses(monkeypatch, raw)

    result = report.generate_report("Summarize ticket volume", AGGREGATES)

    assert result.report.title == "Ticket overview"
    assert result.used_fallback is False
    assert result.attempts == 1
    assert result.report.chart_ids == ["priority", "status"]


def test_invalid_chart_id_is_dropped_and_default_added(monkeypatch):
    _mock_responses(
        monkeypatch,
        _report(chart_ids=["not_a_chart", "priority"]),
    )

    result = report.generate_report("Summarize ticket volume", AGGREGATES)

    assert result.report.chart_ids == ["priority", "status"]
    assert result.dropped_chart_ids == ["not_a_chart"]
    assert result.attempts == 1


def test_missing_required_field_retries_then_accepts_valid_response(monkeypatch):
    invalid = json.loads(_report())
    del invalid["limitations"]
    calls = _mock_responses(monkeypatch, json.dumps(invalid), _report())

    result = report.generate_report("Summarize ticket volume", AGGREGATES)

    assert result.used_fallback is False
    assert result.attempts == 2
    assert len(calls) == 2
    assert "corrected JSON object" in calls[1]["messages"][-1]["content"]


def test_invalid_json_retries_once_then_returns_readable_fallback(monkeypatch):
    raw = "The ticket data has limitations and needs review."
    calls = _mock_responses(monkeypatch, "not json", raw)

    result = report.generate_report("Summarize ticket volume", AGGREGATES)

    assert result.used_fallback is True
    assert result.attempts == 2
    assert len(calls) == 2
    assert result.report.executive_summary == raw
    assert "Structured output failed validation." in result.report.limitations


@pytest.mark.parametrize("variant", ["zero_shot", "few_shot", "cot_style"])
def test_each_prompt_variant_builds_expected_messages(variant):
    messages = build_messages("Summarize tickets", AGGREGATES, variant=variant)

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "IT operations analyst" in messages[0]["content"]
    assert "Summarize tickets" in messages[1]["content"]
    assert "ticket_description" not in messages[1]["content"]
    assert "This raw description must never be sent." not in messages[1]["content"]
    if variant == "few_shot":
        assert messages[0]["content"].count("Format example only") >= 2
        assert "made up" in messages[0]["content"]
    if variant == "cot_style":
        assert '"reasoning"' in messages[0]["content"]


def test_reasoning_field_is_dropped_before_display(monkeypatch):
    _mock_responses(monkeypatch, _report(reasoning="Private evidence check."))

    result = report.generate_report(
        "Summarize ticket volume",
        AGGREGATES,
        variant="cot_style",
    )

    assert result.report.reasoning == "Private evidence check."
    assert "reasoning" not in result.report.model_dump()


def test_unconfigured_provider_error_propagates(monkeypatch):
    from src.copilot.llm import LLMNotConfigured

    def not_configured(*args, **kwargs):
        raise LLMNotConfigured("provider is not configured")

    monkeypatch.setattr(report.llm, "chat", not_configured)

    with pytest.raises(LLMNotConfigured):
        report.generate_report("Summarize ticket volume", AGGREGATES)
