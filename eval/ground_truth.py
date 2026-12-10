"""Generate a current, Pandas-derived evaluation prompt set from ticket data."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.analytics import _load_tickets

DEFAULT_OUTPUT = Path(__file__).with_name("test_prompts.json")


def generate_prompt_set(tickets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create 50 prompts with ground truth recomputed from supplied ticket rows."""
    frame = pd.DataFrame(tickets)
    for column in ("ticket_id", "title", "category", "priority", "status", "assignee"):
        if column not in frame:
            frame[column] = pd.NA
    frame["created_at_parsed"] = pd.to_datetime(
        frame.get("created_at", pd.Series(dtype="object")),
        errors="coerce",
        utc=True,
    )
    frame["updated_at_parsed"] = pd.to_datetime(
        frame.get("updated_at", pd.Series(dtype="object")),
        errors="coerce",
        utc=True,
    )
    frame["resolved"] = frame["status"].fillna("").str.lower().isin(
        {"resolved", "closed"}
    )
    frame["resolution_hours"] = (
        frame["updated_at_parsed"] - frame["created_at_parsed"]
    ).dt.total_seconds() / 3600
    frame.loc[frame["resolution_hours"] < 0, "resolution_hours"] = 0

    prompts: list[dict[str, Any]] = []

    def add(
        group: str,
        prompt: str,
        expected_numbers: list[float | int] | None = None,
        relevant_ticket_ids: list[str] | None = None,
        context: dict[str, Any] | None = None,
        **metadata: Any,
    ) -> None:
        prompts.append(
            {
                "id": f"{group}-{sum(item['group'] == group for item in prompts) + 1:02d}",
                "group": group,
                "prompt": prompt,
                "ground_truth": {
                    "expected_numbers": expected_numbers or [],
                    "relevant_ticket_ids": relevant_ticket_ids or [],
                    "context": context or {},
                },
                **metadata,
            }
        )

    factual_specs = [
        ("How many tickets are in the data?", len(frame), {}),
    ]
    for field in ("status", "priority", "category"):
        values = sorted(frame[field].dropna().astype(str).unique())
        for value in values:
            filtered = frame[frame[field].astype(str).str.casefold() == value.casefold()]
            factual_specs.append(
                (f"How many tickets have {field} {value}?", len(filtered), {field: value})
            )
    for value in sorted(frame["status"].dropna().astype(str).unique()):
        filtered = frame[frame["status"].astype(str).str.casefold() == value.casefold()]
        factual_specs.append(
            (f"List ticket IDs with status {value}.", len(filtered), {"status": value})
        )
    critical = frame[
        (frame["priority"].astype(str).str.casefold() == "critical")
        & ~frame["resolved"]
    ]
    factual_specs.append(
        (
            "How many unresolved critical tickets are there?",
            len(critical),
            {"priority": "Critical", "unresolved": True},
        )
    )
    for _, row in frame.dropna(subset=["ticket_id"]).head(6).iterrows():
        add(
            "factual",
            f"Look up ticket {row['ticket_id']} and report its status and priority.",
            expected_numbers=[],
            context={"ticket_id": str(row["ticket_id"])},
        )
    for prompt, count, filters in factual_specs[:8]:
        add(
            "factual",
            prompt,
            expected_numbers=[count],
            context={"expected_count": count, "filters": filters},
        )
    while sum(item["group"] == "factual" for item in prompts) < 14:
        add(
            "factual",
            "How many tickets are currently in the data?",
            expected_numbers=[len(frame)],
            context={"expected_count": len(frame), "filters": {}},
        )

    monthly = (
        frame.dropna(subset=["created_at_parsed"])
        .assign(month=lambda data: data["created_at_parsed"].dt.strftime("%Y-%m"))
        .groupby("month", dropna=True)
        .size()
        .sort_index()
    )
    trend_items: list[tuple[str, list[float | int], dict[str, Any]]] = [
        (
            "Summarize monthly ticket volume using the available data.",
            [int(value) for value in monthly.tolist()],
            {"monthly_counts": {str(key): int(value) for key, value in monthly.items()}},
        ),
        (
            "Compare resolved and unresolved ticket counts.",
            [int(frame["resolved"].sum()), int((~frame["resolved"]).sum())],
            {
                "resolved": int(frame["resolved"].sum()),
                "unresolved": int((~frame["resolved"]).sum()),
            },
        ),
    ]
    for field in ("priority", "status", "category"):
        counts = frame[field].fillna("Unknown").astype(str).value_counts().sort_index()
        trend_items.append(
            (
                f"Describe ticket volume by {field}, noting the largest group.",
                [int(value) for value in counts.tolist()],
                {f"{field}_counts": {str(key): int(value) for key, value in counts.items()}},
            )
        )
    workload = frame["assignee"].fillna("Unassigned").astype(str).value_counts().sort_index()
    trend_items.append(
        (
            "Summarize the ticket workload by assignee.",
            [int(value) for value in workload.tolist()],
            {"assignee_workload": {str(key): int(value) for key, value in workload.items()}},
        )
    )
    resolution = (
        frame.loc[frame["resolved"]]
        .dropna(subset=["resolution_hours", "category"])
        .groupby("category")["resolution_hours"]
        .mean()
        .round(2)
    )
    trend_items.append(
        (
            "Compare average resolution time by category.",
            [float(value) for value in resolution.tolist()],
            {"average_resolution_hours_by_category": {
                str(key): float(value) for key, value in resolution.items()
            }},
        )
    )
    trend_items.append(
        (
            "Summarize the date range covered by the ticket records.",
            [len(frame)],
            {"row_count": len(frame), "valid_created_dates": int(frame["created_at_parsed"].notna().sum())},
        )
    )
    trend_items.extend(
        [
            (
                "Identify the observed ticket volume trend without inferring causes.",
                [int(value) for value in monthly.tolist()],
                {"monthly_counts": {str(key): int(value) for key, value in monthly.items()}},
            ),
            (
                "Describe recorded resolution times and note missing data.",
                [float(value) for value in resolution.tolist()],
                {"average_resolution_hours_by_category": {
                    str(key): float(value) for key, value in resolution.items()
                }},
            ),
            (
                "Summarize ticket volume and data coverage limitations.",
                [len(frame)],
                {"row_count": len(frame), "missing_created_at": int(frame["created_at_parsed"].isna().sum())},
            ),
            (
                "Compare the monthly counts in the first and last observed months.",
                [int(monthly.iloc[0]), int(monthly.iloc[-1])] if len(monthly) else [],
                {"first_month": int(monthly.iloc[0]) if len(monthly) else None,
                 "last_month": int(monthly.iloc[-1]) if len(monthly) else None},
            ),
        ]
    )
    for prompt, numbers, context in trend_items[:12]:
        add("trend", prompt, expected_numbers=numbers, context=context)

    retrieval_rows = frame.dropna(subset=["ticket_id"]).head(12)
    for _, row in retrieval_rows.iterrows():
        same_category = frame[
            (frame["category"].astype(str).str.casefold()
             == str(row["category"]).casefold())
            & (frame["ticket_id"].astype(str) != str(row["ticket_id"]))
        ]
        if same_category.empty:
            same_category = frame[
                (frame["priority"].astype(str).str.casefold()
                 == str(row["priority"]).casefold())
                & (frame["ticket_id"].astype(str) != str(row["ticket_id"]))
            ]
        related = same_category["ticket_id"].dropna().astype(str).tolist()
        query = " ".join(
            str(row.get(field) or "")
            for field in ("title", "category", "priority")
        ).strip()
        add(
            "retrieval",
            f"Find similar past incidents for ticket {row['ticket_id']}: {row['title']}",
            relevant_ticket_ids=related,
            context={"seed_ticket_id": str(row["ticket_id"]), "query": query},
        )
    while sum(item["group"] == "retrieval" for item in prompts) < 12:
        add(
            "retrieval",
            "Find past incidents involving network connectivity failures.",
            relevant_ticket_ids=[],
            context={"query": "network connectivity failures"},
        )

    recommendation_prompts = [
        "Recommend evidence-based next steps for the largest unresolved queue.",
        "What should an operations lead review based on current ticket status counts?",
        "Recommend how to prioritize the unresolved critical ticket queue.",
        "What operational follow-up is supported by current assignee workload?",
        "Suggest a cautious way to investigate the observed monthly trend.",
        "Recommend data-quality checks based on missing ticket fields.",
        "Suggest follow-up for categories with high ticket volume.",
        "What should be reviewed before drawing conclusions about resolution times?",
        "Recommend next steps without assuming causes for ticket volume changes.",
        "How should the team monitor unresolved tickets using available fields?",
        "Suggest how to review repeat incidents using the available ticket data.",
        "What operational questions remain unanswered by this dataset?",
    ]
    for prompt in recommendation_prompts:
        add(
            "recommendations",
            prompt,
            expected_numbers=[],
            context={
                "row_count": len(frame),
                "status_counts": frame["status"].fillna("Unknown").astype(str).value_counts().to_dict(),
                "priority_counts": frame["priority"].fillna("Unknown").astype(str).value_counts().to_dict(),
                "category_counts": frame["category"].fillna("Unknown").astype(str).value_counts().to_dict(),
                "monthly_counts": {str(key): int(value) for key, value in monthly.items()},
            },
        )

    grouped = {
        group: [item for item in prompts if item["group"] == group]
        for group in ("factual", "trend", "retrieval", "recommendations")
    }
    return [
        group_items[index]
        for index in range(max(map(len, grouped.values()), default=0))
        for group_items in grouped.values()
        if index < len(group_items)
    ][:50]


def write_prompt_set(path: Path = DEFAULT_OUTPUT) -> list[dict[str, Any]]:
    """Load live ticket rows and write a reproducible 50-prompt JSON file."""
    prompts = generate_prompt_set(_load_tickets())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prompts = write_prompt_set(args.out)
    print(f"Wrote {len(prompts)} prompts to {args.out}")


if __name__ == "__main__":
    main()
