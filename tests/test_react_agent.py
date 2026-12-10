import json

import pytest
from sqlalchemy import text

from src.copilot import llm
from src.copilot import react_agent


@pytest.fixture(autouse=True)
def clear_agent_state():
    with react_agent._MEMORY_LOCK:
        react_agent._SESSION_MEMORY.clear()
    yield
    with react_agent._MEMORY_LOCK:
        react_agent._SESSION_MEMORY.clear()


def _configured(monkeypatch):
    monkeypatch.setattr(llm, "get_llm_config", lambda: object())
    monkeypatch.setattr(llm, "is_provider_configured", lambda config: True)


def _action(tool, arguments):
    return json.dumps(
        {"type": "tool_call", "name": tool, "arguments": arguments}
    )


def test_count_question_uses_query_tool_and_returns_tool_result(
    monkeypatch, db_session, make_ticket
):
    session, _ = db_session
    make_ticket(status="Open", priority="Critical")
    _configured(monkeypatch)
    responses = iter(
        [
            _action("query_tickets", {"status": "Open", "priority": "Critical"}),
            json.dumps({"type": "final", "answer": "There is 1 matching ticket."}),
        ]
    )
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: next(responses))

    result = react_agent.chat("count-session", "How many critical tickets are open?", session)

    assert result.mode == "ai"
    assert result.tool_calls[0].name == "query_tickets"
    assert result.tool_calls[0].result["count"] == 1
    assert result.answer == "There is 1 matching ticket."


def test_follow_up_reuses_previous_filters(monkeypatch, db_session, make_ticket):
    session, _ = db_session
    make_ticket(status="Open", priority="Critical")
    make_ticket(status="Resolved", priority="Critical")
    _configured(monkeypatch)
    responses = iter(
        [
            _action("query_tickets", {"priority": "Critical"}),
            json.dumps({"type": "final", "answer": "There are 2 critical tickets."}),
            _action("query_tickets", {}),
            json.dumps({"type": "final", "answer": "There is 1 still open."}),
        ]
    )
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: next(responses))

    react_agent.chat("follow-up-session", "How many critical tickets?", session)
    follow_up = react_agent.chat(
        "follow-up-session", "And how many of those are still open?", session
    )

    assert follow_up.tool_calls[0].args == {
        "priority": "Critical",
        "status": "Open",
    }
    assert follow_up.tool_calls[0].result["filters"] == {
        "priority": "Critical",
        "status": "Open",
    }


def test_invalid_tool_arguments_are_returned_as_tool_error(monkeypatch, db_session):
    session, _ = db_session
    _configured(monkeypatch)
    captured = []
    responses = iter(
        [
            _action("query_tickets", {"status": "Definitely Not A Status"}),
            json.dumps({"type": "final", "answer": "The filter was invalid."}),
        ]
    )

    def fake_chat(messages, **kwargs):
        captured.extend(messages)
        return next(responses)

    monkeypatch.setattr(llm, "chat", fake_chat)
    result = react_agent.chat("invalid-args", "Count tickets", session)

    assert result.tool_calls[0].result["error"].startswith("Invalid query_tickets")
    assert "Invalid query_tickets" in captured[-1]["content"]


def test_agent_tool_schema_has_no_sql_and_rejects_sql_arguments(db_session, make_ticket):
    session, _ = db_session
    ticket = make_ticket()
    before = session.query(react_agent.Ticket).count()

    result = react_agent.query_tickets(
        {"sql": f"DELETE FROM tickets WHERE ticket_id = '{ticket.ticket_id}'"},
        session,
    )

    assert {tool["name"] for tool in react_agent.TOOL_DEFINITIONS} == {
        "query_tickets",
        "run_analytics",
        "find_similar_tickets",
    }
    assert result["error"].startswith("Invalid query_tickets")
    assert session.query(react_agent.Ticket).count() == before
    with react_agent._read_only_agent_session(session):
        with pytest.raises(PermissionError, match="read-only"):
            session.execute(text("DELETE FROM tickets"))


def test_agent_stops_after_five_tool_iterations(monkeypatch, db_session):
    session, _ = db_session
    _configured(monkeypatch)
    monkeypatch.setattr(
        llm,
        "chat",
        lambda *args, **kwargs: _action("run_analytics", {"metric": "total_tickets"}),
    )

    result = react_agent.chat("iteration-cap", "How many tickets?", session)

    assert len(result.tool_calls) == react_agent.MAX_TOOL_ITERATIONS
    assert "five-step tool limit" in result.answer


def test_no_llm_uses_deterministic_query_fallback(
    monkeypatch, db_session, make_ticket
):
    session, _ = db_session
    make_ticket(status="Open")
    monkeypatch.setattr(llm, "get_llm_config", lambda: object())
    monkeypatch.setattr(llm, "is_provider_configured", lambda config: False)
    monkeypatch.setattr(
        llm,
        "chat",
        lambda *args, **kwargs: pytest.fail("LLM must not be called in fallback mode"),
    )

    result = react_agent.chat("fallback-session", "How many tickets are open?", session)

    assert result.mode == "fallback"
    assert "AI mode is off" in result.answer
    assert result.tool_calls[0].name == "query_tickets"
    assert result.tool_calls[0].result["count"] >= 1
    assert result.cited_ticket_ids


def test_final_answer_citations_are_limited_to_tool_results(monkeypatch, db_session, make_ticket):
    session, _ = db_session
    ticket = make_ticket()
    _configured(monkeypatch)
    responses = iter(
        [
            _action("query_tickets", {"ticket_id": ticket.ticket_id}),
            json.dumps(
                {
                    "type": "final",
                    "answer": (
                        f"Ticket {ticket.ticket_id} and INC-999999 are relevant; "
                        "there were 987654 similar cases."
                    ),
                }
            ),
        ]
    )
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: next(responses))

    result = react_agent.chat("citation-session", f"Look up {ticket.ticket_id}", session)

    assert result.cited_ticket_ids == [ticket.ticket_id]
    assert "INC-999999" not in result.answer
    assert "[unsupported ticket citation removed]" in result.answer
    assert "987654" not in result.answer
    assert "[unsupported numeric claim removed]" in result.answer
