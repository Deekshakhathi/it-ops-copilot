"""Structured report parsing, validation, and safe chart selection."""

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ALLOWED_CHART_IDS = frozenset(
    {
        "priority",
        "status",
        "category",
        "monthly",
        "resolution_by_category",
        "assignee_workload",
    }
)
DEFAULT_CHART_ORDER = (
    "priority",
    "status",
    "category",
    "monthly",
    "resolution_by_category",
    "assignee_workload",
)
MAX_LIST_ITEMS = 12
MAX_TEXT_LENGTH = 2000


class AnalyticsReport(BaseModel):
    """Validated report fields consumed by the analytics UI."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=160)
    executive_summary: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    key_findings: list[str] = Field(max_length=MAX_LIST_ITEMS)
    recommendations: list[str] = Field(max_length=MAX_LIST_ITEMS)
    limitations: list[str] = Field(min_length=1, max_length=MAX_LIST_ITEMS)
    chart_ids: list[str] = Field(max_length=12)
    reasoning: str | None = Field(default=None, exclude=True, max_length=MAX_TEXT_LENGTH)

    @field_validator(
        "key_findings",
        "recommendations",
        "limitations",
        "chart_ids",
        mode="before",
    )
    @classmethod
    def trim_list(cls, value: Any) -> Any:
        """Bound list sizes and each text value before schema validation."""
        if not isinstance(value, list):
            return value
        trimmed = value[:MAX_LIST_ITEMS]
        return [
            item[:MAX_TEXT_LENGTH].strip() if isinstance(item, str) else item
            for item in trimmed
        ]


@dataclass(frozen=True)
class ValidationResult:
    """Validated report plus metadata used by callers and evaluation."""

    report: AnalyticsReport
    used_fallback: bool
    attempts: int
    dropped_chart_ids: list[str]


def _extract_json_object(raw_text: str) -> str:
    """Strip fences and extract the first complete JSON object from text."""
    text = raw_text.strip()
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)

    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            _, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return text[index : index + end]
    raise json.JSONDecodeError("No complete JSON object found", text, 0)


def _chart_data(aggregates: Mapping[str, Any]) -> Mapping[str, Any]:
    charts = aggregates.get("charts")
    if isinstance(charts, Mapping):
        return charts
    return aggregates


def _default_charts(aggregates: Mapping[str, Any]) -> list[str]:
    chart_data = _chart_data(aggregates)
    selected = [
        chart_id
        for chart_id in DEFAULT_CHART_ORDER
        if chart_id in ALLOWED_CHART_IDS
        and isinstance(chart_data.get(chart_id), list)
        and chart_data.get(chart_id)
    ]
    for chart_id in DEFAULT_CHART_ORDER:
        if chart_id in ALLOWED_CHART_IDS and chart_id not in selected:
            selected.append(chart_id)
        if len(selected) >= 2:
            break
    return selected[:4]


def _select_charts(
    requested: list[str], aggregates: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    allowed = [chart_id for chart_id in requested if chart_id in ALLOWED_CHART_IDS]
    dropped = list(dict.fromkeys(chart_id for chart_id in requested if chart_id not in ALLOWED_CHART_IDS))
    selected = list(dict.fromkeys(allowed))[:4]

    if len(selected) < 2:
        for chart_id in _default_charts(aggregates):
            if chart_id not in selected:
                selected.append(chart_id)
            if len(selected) >= 2:
                break
    return selected[:4], dropped


def validate_report(raw_text: str, aggregates: Mapping[str, Any]) -> ValidationResult:
    """Parse and validate a model reply, normalizing its chart IDs."""
    json_text = _extract_json_object(raw_text)
    payload = json.loads(json_text)
    report = AnalyticsReport.model_validate(payload)
    selected, dropped = _select_charts(report.chart_ids, aggregates)
    report = report.model_copy(update={"chart_ids": selected})
    return ValidationResult(
        report=report,
        used_fallback=False,
        attempts=1,
        dropped_chart_ids=dropped,
    )


def fallback_result(raw_text: str, aggregates: Mapping[str, Any]) -> ValidationResult:
    """Make an explicitly marked readable report after structured output fails."""
    readable = raw_text.strip() or "The model returned no readable report text."
    report = AnalyticsReport(
        title="IT operations report",
        executive_summary=readable[:MAX_TEXT_LENGTH],
        key_findings=[],
        recommendations=[],
        limitations=["Structured output failed validation."],
        chart_ids=_default_charts(aggregates),
    )
    return ValidationResult(
        report=report,
        used_fallback=True,
        attempts=2,
        dropped_chart_ids=[],
    )


__all__ = [
    "ALLOWED_CHART_IDS",
    "AnalyticsReport",
    "ValidationError",
    "ValidationResult",
    "fallback_result",
    "validate_report",
]
