"""Python-computed IT ticket analytics and grounded report endpoints."""

from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Literal, Mapping

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from src.copilot import llm
from src.copilot.prompts import PromptVariant
from src.copilot.report import generate_report
from src.copilot.validation import (
    ALLOWED_CHART_IDS,
    AnalyticsReport,
    ValidationResult,
)
from src.database.db import engine

router = APIRouter(prefix="/api/analytics", tags=["AI Analytics"])

EXPECTED_FIELDS = (
    "ticket_id",
    "title",
    "category",
    "priority",
    "status",
    "assignee",
    "created_at",
    "updated_at",
    "resolution_notes",
)

EXAMPLE_PROMPTS = [
    "Summarize ticket volume by priority and identify the largest queue.",
    "Describe the month-by-month ticket volume trend using the available data.",
    "Compare average resolution times across categories and state data limitations.",
    "Review unresolved critical tickets and suggest evidence-based next steps.",
    "Compare assignee workloads without inferring performance or causes.",
]


class AnalyticsRequest(BaseModel):
    prompt: str = Field(min_length=8, max_length=2000)
    variant: Literal["zero_shot", "few_shot", "cot_style"] = "zero_shot"


def _load_tickets() -> list[dict[str, Any]]:
    """Load existing ticket rows; schema columns are discovered dynamically."""
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT * FROM tickets ORDER BY created_at DESC")).mappings().all()
    return [dict(row) for row in rows]


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def _datetime_sort_key(value: datetime) -> float:
    if value.tzinfo:
        return value.timestamp()
    return value.replace(tzinfo=None).timestamp()


def _is_resolved(ticket: Mapping[str, Any]) -> bool:
    return str(ticket.get("status") or "").strip().lower() in {"resolved", "closed"}


def _chart_rows(counts: Mapping[str, int | float]) -> list[dict[str, Any]]:
    return [{"label": str(label), "value": value} for label, value in counts.items()]


def build_aggregates(tickets: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute compact report context and chart series from ticket rows.

    Only aggregates, ticket identifiers, and titles for unresolved critical
    tickets are included. Raw descriptions and resolution notes are excluded.
    """
    total = len(tickets)
    priorities = Counter(str(t.get("priority") or "Unknown") for t in tickets)
    statuses = Counter(str(t.get("status") or "Unknown") for t in tickets)
    categories = Counter(str(t.get("category") or "Unknown") for t in tickets)
    assignees = Counter(str(t.get("assignee") or "Unassigned") for t in tickets)
    monthly: Counter[str] = Counter()
    resolution_hours: dict[str, list[float]] = defaultdict(list)
    resolved_count = 0
    unresolved_critical = []
    created_dates = []

    for ticket in tickets:
        created = _parse_dt(ticket.get("created_at"))
        updated = _parse_dt(ticket.get("updated_at"))
        if created:
            created_dates.append(created)
            monthly[created.strftime("%Y-%m")] += 1
        if _is_resolved(ticket):
            resolved_count += 1
            if created and updated:
                # Normalize mixed timezone awareness before subtraction.
                if created.tzinfo and not updated.tzinfo:
                    updated = updated.replace(tzinfo=created.tzinfo)
                elif updated.tzinfo and not created.tzinfo:
                    created = created.replace(tzinfo=updated.tzinfo)
                elapsed = max(0.0, (updated - created).total_seconds() / 3600)
                resolution_hours[str(ticket.get("category") or "Unknown")].append(elapsed)
        if (
            str(ticket.get("priority") or "").strip().lower() == "critical"
            and not _is_resolved(ticket)
        ):
            unresolved_critical.append(
                {
                    "ticket_id": ticket.get("ticket_id"),
                    "title": ticket.get("title"),
                    "status": ticket.get("status"),
                    "assignee": ticket.get("assignee"),
                }
            )

    unresolved_count = total - resolved_count
    average_by_category = {
        category: round(sum(hours) / len(hours), 2)
        for category, hours in sorted(resolution_hours.items())
        if hours
    }
    all_resolution_durations = [
        duration for values in resolution_hours.values() for duration in values
    ]
    overall_average = (
        round(sum(all_resolution_durations) / len(all_resolution_durations), 2)
        if all_resolution_durations
        else None
    )

    charts = {
        "priority": _chart_rows(dict(sorted(priorities.items()))),
        "status": _chart_rows(dict(sorted(statuses.items()))),
        "category": _chart_rows(dict(sorted(categories.items()))),
        "monthly": _chart_rows(dict(sorted(monthly.items()))),
        "resolution_by_category": _chart_rows(average_by_category),
        "assignee_workload": _chart_rows(dict(assignees.most_common())),
    }
    present_fields = set().union(*(ticket.keys() for ticket in tickets)) if tickets else set()
    missing_fields = {
        field: sum(1 for ticket in tickets if not ticket.get(field))
        for field in EXPECTED_FIELDS
        if field not in present_fields or any(not ticket.get(field) for ticket in tickets)
    }
    valid_dates = sorted(created_dates, key=_datetime_sort_key)
    data_scope = {
        "row_count": total,
        "date_range": {
            "start": valid_dates[0].isoformat() if valid_dates else None,
            "end": valid_dates[-1].isoformat() if valid_dates else None,
        },
        "missing_fields": missing_fields,
    }
    aggregates: dict[str, Any] = {
        "volume": {
            "by_priority": dict(sorted(priorities.items())),
            "by_status": dict(sorted(statuses.items())),
            "by_category": dict(sorted(categories.items())),
            "by_month": dict(sorted(monthly.items())),
        },
        "resolution": {
            "resolved_count": resolved_count,
            "unresolved_count": unresolved_count,
            "average_hours": overall_average,
            "average_hours_by_category": average_by_category,
        },
        "assignee_workload": dict(assignees.most_common()),
        "unresolved_critical_tickets": unresolved_critical[:30],
        "data_scope": data_scope,
        "charts": charts,
        "available_chart_ids": sorted(ALLOWED_CHART_IDS),
    }

    sla_fields = sorted(
        field
        for field in present_fields
        if "sla" in str(field).lower()
    )
    if sla_fields:
        aggregates["sla_data"] = {
            field: {
                "present_count": sum(
                    1 for ticket in tickets if ticket.get(field) is not None
                ),
                "values": dict(
                    Counter(
                        str(ticket[field])
                        for ticket in tickets
                        if ticket.get(field) is not None
                    )
                ),
            }
            for field in sla_fields
        }

    return aggregates


def _legacy_analytics(aggregates: Mapping[str, Any]) -> dict[str, Any]:
    volume = aggregates["volume"]
    resolution = aggregates["resolution"]
    return {
        "metrics": {
            "total_tickets": aggregates["data_scope"]["row_count"],
            "resolved_tickets": resolution["resolved_count"],
            "unresolved_tickets": resolution["unresolved_count"],
            "critical_unresolved": len(aggregates["unresolved_critical_tickets"]),
            "average_resolution_hours": resolution["average_hours"],
        },
        "charts": aggregates["charts"],
        "context": {
            "total_tickets": aggregates["data_scope"]["row_count"],
            "resolved_or_closed": resolution["resolved_count"],
            "not_resolved_or_closed": resolution["unresolved_count"],
            "average_resolution_hours": resolution["average_hours"],
            "priority_counts": volume["by_priority"],
            "status_counts": volume["by_status"],
            "category_counts": volume["by_category"],
            "assignee_ticket_counts": aggregates["assignee_workload"],
            "monthly_ticket_counts": volume["by_month"],
            "unresolved_critical_tickets": aggregates["unresolved_critical_tickets"],
            "resolution_hours_by_category": resolution["average_hours_by_category"],
            "available_chart_ids": aggregates["available_chart_ids"],
            "data_scope": aggregates["data_scope"],
            **({"sla_data": aggregates["sla_data"]} if "sla_data" in aggregates else {}),
        },
    }


def _deterministic_report(aggregates: Mapping[str, Any]) -> ValidationResult:
    """Build a no-LLM report using only precomputed Python aggregates."""
    volume = aggregates["volume"]
    resolution = aggregates["resolution"]
    scope = aggregates["data_scope"]
    top_category = max(volume["by_category"], key=volume["by_category"].get) if volume["by_category"] else None
    summary = (
        f"Analysis covers {scope['row_count']} ticket records. "
        f"{resolution['resolved_count']} are resolved or closed and "
        f"{resolution['unresolved_count']} are unresolved."
    )
    findings = [
        f"Ticket volume by priority: {volume['by_priority']}.",
        f"Ticket volume by status: {volume['by_status']}.",
    ]
    if top_category:
        findings.append(
            f"The largest category is {top_category} "
            f"({volume['by_category'][top_category]} tickets)."
        )
    if resolution["average_hours"] is not None:
        findings.append(
            f"Average recorded resolution time is {resolution['average_hours']} hours."
        )
    recommendations = []
    if aggregates["unresolved_critical_tickets"]:
        recommendations.append(
            "Review the listed unresolved critical tickets and confirm ownership and next actions."
        )
    if not recommendations:
        recommendations.append(
            "Review the computed workload and trend breakdowns against operational priorities."
        )
    limitations = [
        f"Created-date range: {scope['date_range']['start'] or 'unavailable'} to "
        f"{scope['date_range']['end'] or 'unavailable'}.",
        f"Missing or empty fields by ticket count: {scope['missing_fields'] or 'none recorded'}.",
    ]
    if "sla_data" not in aggregates:
        limitations.append("No SLA fields are present in the data; SLA performance cannot be assessed.")
    report_model = AnalyticsReport(
        title="Deterministic IT operations summary",
        executive_summary=summary,
        key_findings=findings[:12],
        recommendations=recommendations[:12],
        limitations=limitations,
        chart_ids=["priority", "status", "category", "monthly"],
    )
    return ValidationResult(
        report=report_model,
        used_fallback=True,
        attempts=0,
        dropped_chart_ids=[],
    )


def _generate_report(
    prompt: str,
    aggregates: Mapping[str, Any],
    variant: PromptVariant,
) -> ValidationResult:
    try:
        return generate_report(prompt, aggregates, variant=variant, temperature=0.2)
    except llm.LLMNotConfigured:
        return _deterministic_report(aggregates)


def _response(
    prompt: str,
    variant: PromptVariant,
    aggregates: dict[str, Any],
) -> dict[str, Any]:
    result = _generate_report(prompt, aggregates, variant)
    report_data = result.report.model_dump(exclude={"reasoning"})
    return {
        "report": report_data,
        "chart_ids": report_data["chart_ids"],
        "used_fallback": result.used_fallback,
        "attempts": result.attempts,
        "dropped_chart_ids": result.dropped_chart_ids,
        "aggregates_used": aggregates,
    }


def _build_analytics(tickets: list[dict[str, Any]]) -> dict[str, Any]:
    """Compatibility adapter for the existing `/generate` response shape."""
    return _legacy_analytics(build_aggregates(tickets))


@router.get("/examples")
def analytics_examples() -> dict[str, list[str]]:
    """Return example prompts for the Analytics Studio."""
    return {"examples": EXAMPLE_PROMPTS}


@router.post("/report")
def generate_analytics_report(payload: AnalyticsRequest) -> dict[str, Any]:
    """Return a structured report and the exact aggregates used to produce it."""
    try:
        tickets = _load_tickets()
        if not tickets:
            raise HTTPException(status_code=404, detail="There are no tickets to analyse yet.")
        return _response(payload.prompt, payload.variant, build_aggregates(tickets))
    except HTTPException:
        raise
    except llm.LLMCallFailed as exc:
        raise HTTPException(status_code=502, detail=f"Analytics provider failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analytics generation failed: {exc}") from exc


@router.post("/generate")
def generate_analytics(payload: AnalyticsRequest) -> dict[str, Any]:
    """Legacy report endpoint retained for existing clients."""
    try:
        tickets = _load_tickets()
        if not tickets:
            raise HTTPException(status_code=404, detail="There are no tickets to analyse yet.")
        analytics = _build_analytics(tickets)
        result = _generate_report(payload.prompt, analytics["context"], payload.variant)
        report_data = result.report.model_dump(exclude={"reasoning"})
        report_data["report_title"] = report_data.pop("title")
        return {
            "report": report_data,
            **analytics,
            "ticket_count_analysed": len(tickets),
            "used_fallback": result.used_fallback,
            "attempts": result.attempts,
            "dropped_chart_ids": result.dropped_chart_ids,
        }
    except HTTPException:
        raise
    except llm.LLMCallFailed as exc:
        raise HTTPException(status_code=502, detail=f"Analytics provider failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analytics generation failed: {exc}") from exc
