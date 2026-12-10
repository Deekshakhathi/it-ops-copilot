import json

import pandas as pd

from eval.ground_truth import generate_prompt_set
from eval.run_eval import run_evaluation
from eval.summarize import (
    extract_numbers,
    load_human_ratings,
    precision_at_k,
    score_record,
    summarize_results,
)


def _toy_tickets():
    return [
        {
            "ticket_id": "TST-101",
            "title": "VPN connection failure",
            "description": "Remote users cannot connect to VPN",
            "category": "Network",
            "priority": "High",
            "status": "Open",
            "assignee": "Ari",
            "created_at": "2025-01-02T10:00:00",
            "updated_at": "2025-01-02T12:00:00",
        },
        {
            "ticket_id": "TST-102",
            "title": "VPN connection failure for remote staff",
            "description": "VPN connection times out",
            "category": "Network",
            "priority": "Critical",
            "status": "Resolved",
            "assignee": "Sam",
            "created_at": "2025-01-03T10:00:00",
            "updated_at": "2025-01-03T16:00:00",
        },
        {
            "ticket_id": "TST-103",
            "title": "Slow database query",
            "description": "Database requests time out",
            "category": "Database",
            "priority": "Medium",
            "status": "In Progress",
            "assignee": "Ari",
            "created_at": "2025-02-01T10:00:00",
            "updated_at": "2025-02-01T11:00:00",
        },
    ]


def test_number_extraction_skips_dates_and_ticket_id_digits():
    assert extract_numbers(
        "Found 12 tickets on 2025-01-30; see INC-1234 and 4.5 hours."
    ) == [12.0, 4.5]


def test_precision_at_k_toy_example():
    assert precision_at_k(
        ["TST-1", "TST-2", "TST-3"],
        ["TST-2", "TST-3"],
        2,
    ) == 0.5


def test_groundedness_citations_must_be_in_supplied_context():
    score = score_record({
        "answer": "Related records: TST-2.",
        "group": "retrieval",
        "ground_truth": {"relevant_ticket_ids": ["TST-2"]},
        "evaluation_context": {"retrieved_tickets": [{"ticket_id": "TST-1"}]},
        "retrieved_ids": ["TST-1"],
    })
    assert score["groundedness"] == 0.0
    assert score["hallucination_rate"] == 1.0


def test_ground_truth_counts_match_pandas():
    tickets = _toy_tickets()
    prompts = generate_prompt_set(tickets)
    frame = pd.DataFrame(tickets)
    open_count = int((frame["status"] == "Open").sum())
    matching = [
        item for item in prompts
        if item["prompt"] == "How many tickets have status Open?"
    ]
    assert len(prompts) == 50
    assert len(matching) == 1
    assert matching[0]["ground_truth"]["expected_numbers"] == [open_count]
    assert sum(item["group"] == "factual" for item in prompts) == 14
    assert sum(item["group"] == "trend" for item in prompts) == 12
    assert sum(item["group"] == "retrieval" for item in prompts) == 12
    assert sum(item["group"] == "recommendations" for item in prompts) == 12


def test_runner_resumes_without_repeating_completed_rows(tmp_path, monkeypatch):
    tickets = _toy_tickets()
    prompts = generate_prompt_set(tickets)[:1]
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr("eval.run_eval._load_tickets", lambda: tickets)
    monkeypatch.setattr("src.copilot.react_agent._execute_tool", lambda *args, **kwargs: {})

    first = run_evaluation(
        prompts,
        ["openai:mock-model"],
        ["zero_shot"],
        output,
        mock_llm=True,
    )
    second = run_evaluation(
        prompts,
        ["openai:mock-model"],
        ["zero_shot"],
        output,
        mock_llm=True,
    )

    assert len(first) == 1
    assert second == []
    assert len(output.read_text().splitlines()) == 1
    assert json.loads(output.read_text().splitlines()[0])["prompt_id"] == prompts[0]["id"]


def test_mock_run_generates_summary_and_chart(tmp_path, monkeypatch):
    tickets = _toy_tickets()
    prompts = generate_prompt_set(tickets)[:2]
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr("eval.run_eval._load_tickets", lambda: tickets)
    run_evaluation(
        prompts,
        ["ollama:llama3.1"],
        ["zero_shot"],
        output,
        mock_llm=True,
    )
    records = [json.loads(line) for line in output.read_text().splitlines()]
    summary = tmp_path / "summary.md"

    markdown = summarize_results(records, summary)

    assert summary.exists()
    assert "IT Ops Copilot Evaluation" in markdown
    assert "llama3.1" in markdown
    assert (tmp_path / "evaluation_metrics.png").exists()


def test_mock_run_exercises_report_and_retrieval_pipelines(tmp_path, monkeypatch):
    tickets = _toy_tickets()
    prompts = generate_prompt_set(tickets)
    selected = [
        next(item for item in prompts if item["group"] == "trend"),
        next(item for item in prompts if item["group"] == "retrieval"),
    ]
    monkeypatch.setattr("eval.run_eval._load_tickets", lambda: tickets)
    monkeypatch.setattr(
        "eval.run_eval.retrieve_similar_tickets",
        lambda query, top_k=5: [
            {
                "ticket_id": "TST-102",
                "title": "VPN connection failure for remote staff",
                "similarity_score": 0.9,
            }
        ],
    )
    monkeypatch.setattr(
        "eval.run_eval.explain_similar_query",
        lambda query, results: {
            "generated": True,
            "explanation": "Retrieved records share network context.",
            "similar_tickets": results,
        },
    )
    output = tmp_path / "report-and-retrieval.jsonl"

    written = run_evaluation(
        selected,
        ["openai:mock-model"],
        ["few_shot"],
        output,
        mock_llm=True,
    )

    assert written[0]["report"]["title"] == "Mock evaluation report"
    assert written[1]["retrieved_ids"] == ["TST-102"]
    assert written[1]["group"] == "retrieval"


def test_human_ratings_are_loaded_and_validated(tmp_path):
    ratings = tmp_path / "ratings.csv"
    ratings.write_text(
        "prompt_id,model,variant,rating,comment\n"
        "factual-01,gpt-4o-mini,zero_shot,5,Useful\n",
        encoding="utf-8",
    )
    assert load_human_ratings(ratings) == {("gpt-4o-mini", "zero_shot"): 5.0}
    ratings.write_text(
        "prompt_id,model,variant,rating,comment\n"
        "factual-01,gpt-4o-mini,zero_shot,6,Invalid\n",
        encoding="utf-8",
    )
    import pytest

    with pytest.raises(ValueError, match="1-5"):
        load_human_ratings(ratings)
