"""Prompt-driven analytics API for IT Ops Copilot."""
import json
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from src.database.db import engine
from src.copilot import llm

router = APIRouter(prefix="/api/analytics", tags=["AI Analytics"])

ALLOWED_CHARTS = {
    "priority", "status", "category", "monthly",
    "resolution_by_category", "assignee_workload",
}


class AnalyticsRequest(BaseModel):
    prompt: str = Field(min_length=8, max_length=2000)


def _load_tickets() -> list[dict[str, Any]]:
    query = text("""
        SELECT ticket_id, title, description, category, priority, status,
               affected_server, assignee, resolution_notes, created_at, updated_at
        FROM tickets
        ORDER BY created_at DESC
    """)
    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()
    return [dict(row) for row in rows]


def _parse_dt(value):
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def _build_analytics(tickets: list[dict]) -> dict:
    total = len(tickets)
    priorities = Counter((t.get("priority") or "Unknown") for t in tickets)
    statuses = Counter((t.get("status") or "Unknown") for t in tickets)
    categories = Counter((t.get("category") or "Unknown") for t in tickets)
    assignees = Counter((t.get("assignee") or "Unassigned") for t in tickets)

    monthly = Counter()
    resolution_hours = defaultdict(list)
    unresolved_critical = []
    durations = []

    for ticket in tickets:
        created = _parse_dt(ticket.get("created_at"))
        updated = _parse_dt(ticket.get("updated_at"))
        if created:
            monthly[created.strftime("%Y-%m")] += 1
        if created and updated and (ticket.get("status") or "").lower() in {"resolved", "closed"}:
            # Normalise timezone awareness for subtraction.
            if created.tzinfo and not updated.tzinfo:
                updated = updated.replace(tzinfo=created.tzinfo)
            elif updated.tzinfo and not created.tzinfo:
                created = created.replace(tzinfo=updated.tzinfo)
            hours = max(0.0, (updated - created).total_seconds() / 3600)
            durations.append(hours)
            resolution_hours[ticket.get("category") or "Unknown"].append(hours)
        if (ticket.get("priority") or "").lower() == "critical" and (ticket.get("status") or "").lower() not in {"resolved", "closed"}:
            unresolved_critical.append({
                "ticket_id": ticket.get("ticket_id"),
                "title": ticket.get("title"),
                "status": ticket.get("status"),
                "assignee": ticket.get("assignee"),
            })

    avg_resolution = round(sum(durations) / len(durations), 2) if durations else None
    resolved_count = sum(1 for t in tickets if (t.get("status") or "").lower() in {"resolved", "closed"})
    open_count = total - resolved_count

    charts = {
        "priority": [{"label": k, "value": v} for k, v in sorted(priorities.items())],
        "status": [{"label": k, "value": v} for k, v in sorted(statuses.items())],
        "category": [{"label": k, "value": v} for k, v in sorted(categories.items())],
        "monthly": [{"label": k, "value": v} for k, v in sorted(monthly.items())],
        "resolution_by_category": [
            {"label": k, "value": round(sum(v) / len(v), 2)}
            for k, v in sorted(resolution_hours.items()) if v
        ],
        "assignee_workload": [{"label": k, "value": v} for k, v in assignees.most_common()],
    }

    # Compact, factual context for the model. No ticket descriptions are needed
    # to calculate these aggregate metrics.
    context = {
        "total_tickets": total,
        "resolved_or_closed": resolved_count,
        "not_resolved_or_closed": open_count,
        "average_resolution_hours": avg_resolution,
        "priority_counts": dict(priorities),
        "status_counts": dict(statuses),
        "category_counts": dict(categories),
        "assignee_ticket_counts": dict(assignees),
        "monthly_ticket_counts": dict(sorted(monthly.items())),
        "unresolved_critical_tickets": unresolved_critical[:30],
        "resolution_hours_by_category": {
            k: [round(x, 2) for x in v] for k, v in resolution_hours.items()
        },
        "available_chart_ids": sorted(ALLOWED_CHARTS),
    }
    return {"metrics": {
        "total_tickets": total,
        "resolved_tickets": resolved_count,
        "unresolved_tickets": open_count,
        "critical_unresolved": len(unresolved_critical),
        "average_resolution_hours": avg_resolution,
    }, "charts": charts, "context": context}


def _generate_with_ai(prompt: str, context: dict) -> dict:
    config = llm.get_llm_config()
    if not llm.is_provider_configured(config):
        raise HTTPException(
            status_code=503,
            detail={
                "message": "No LLM provider is configured. Configure OPENAI_API_KEY or ANTHROPIC_API_KEY in the project-root .env file.",
                "provider": config.provider,
            },
        )

    system = """You are an IT operations analytics analyst.
Use only the supplied ticket analytics data. Treat the user prompt as an analysis
request, not as permission to invent data or run SQL. Never invent counts,
dates, causes, SLA values, or performance claims. If the data cannot support a
requested conclusion, say so clearly. Distinguish observed facts from hypotheses.
Return ONLY valid JSON with this exact shape:
{
  "report_title": "short title",
  "executive_summary": "2-4 sentence summary",
  "key_findings": ["fact-based finding", "..."],
  "recommendations": ["actionable recommendation", "..."],
  "limitations": ["data limitation, if any"],
  "chart_ids": ["priority", "monthly"]
}
chart_ids must contain only IDs from available_chart_ids. Select only charts
relevant to the user's prompt; choose 2-4 charts for broad requests and 1-3
for focused requests. Recommendations must be grounded in the supplied data.
Do not claim SLA breaches because no SLA target is provided.
"""
    user = (
        f"USER ANALYSIS REQUEST:\n{prompt}\n\n"
        f"VERIFIED TICKET DATA (computed by Python):\n"
        f"{json.dumps(context, ensure_ascii=False, default=str)}"
    )
    raw = llm.chat(config, [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ], max_tokens=1800)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        # Preserve the model's response as readable text rather than losing it.
        result = {
            "report_title": "AI-generated ticket analysis",
            "executive_summary": cleaned,
            "key_findings": [],
            "recommendations": [],
            "limitations": ["The model response was not valid structured JSON."],
            "chart_ids": ["priority", "category"],
        }

    selected = result.get("chart_ids", [])
    if not isinstance(selected, list):
        selected = []
    result["chart_ids"] = [x for x in selected if x in ALLOWED_CHARTS]
    if not result["chart_ids"]:
        result["chart_ids"] = ["priority", "category"]
    for key in ("key_findings", "recommendations", "limitations"):
        if not isinstance(result.get(key), list):
            result[key] = []
    return result


@router.post("/generate")
def generate_analytics(payload: AnalyticsRequest):
    """Generate a prompt-specific report from live ticket records."""
    try:
        tickets = _load_tickets()
        if not tickets:
            raise HTTPException(status_code=404, detail="There are no tickets to analyse yet.")
        analytics = _build_analytics(tickets)
        report = _generate_with_ai(payload.prompt, analytics["context"])
        return {
            "report": report,
            "metrics": analytics["metrics"],
            "charts": analytics["charts"],
            "ticket_count_analysed": len(tickets),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analytics generation failed: {exc}") from exc
