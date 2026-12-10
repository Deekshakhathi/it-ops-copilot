"""Generation workflow for validated, grounded analytics reports."""

import json
from collections.abc import Mapping
from typing import Any

from src.copilot import llm
from src.copilot import guardrails
from src.copilot.prompts import (
    DEFAULT_TEMPERATURE,
    PromptVariant,
    build_messages,
)
from src.copilot.validation import (
    ValidationError,
    ValidationResult,
    fallback_result,
    validate_report,
)

VALIDATION_RETRY_INSTRUCTION = (
    "Your previous response did not satisfy the required JSON schema. "
    "Return a corrected JSON object matching the schema exactly. Do not add "
    "prose, markdown, or unsupported facts."
)


def _apply_report_guardrails(
    result: ValidationResult,
    aggregates: Mapping[str, Any],
) -> ValidationResult:
    report, warnings = guardrails.apply_report_checks(result.report, aggregates)
    guardrails.log_validation_outcome(
        "analytics_report",
        "valid_with_warnings" if warnings else "valid",
        warnings,
    )
    return ValidationResult(
        report=report,
        used_fallback=result.used_fallback,
        attempts=result.attempts,
        dropped_chart_ids=result.dropped_chart_ids,
    )


def generate_report(
    user_prompt: str,
    aggregates: Mapping[str, Any],
    variant: PromptVariant = "zero_shot",
    temperature: float = DEFAULT_TEMPERATURE,
) -> ValidationResult:
    """Generate a validated report, retrying structured output once.

    Provider configuration and call failures propagate as the typed errors
    defined by the shared provider layer.
    """
    messages = build_messages(user_prompt, aggregates, variant)
    raw_text = ""
    for attempt in range(1, 3):
        if attempt == 2:
            messages = [
                *messages,
                {"role": "assistant", "content": raw_text},
                {"role": "user", "content": VALIDATION_RETRY_INSTRUCTION},
            ]
        raw_text = llm.chat(messages, temperature=temperature, json_mode=True)
        try:
            result = validate_report(raw_text, aggregates)
            result = ValidationResult(
                report=result.report,
                used_fallback=False,
                attempts=attempt,
                dropped_chart_ids=result.dropped_chart_ids,
            )
            return _apply_report_guardrails(result, aggregates)
        except (json.JSONDecodeError, ValidationError):
            guardrails.log_validation_outcome("analytics_report", "invalid")
            if attempt == 2:
                return _apply_report_guardrails(
                    fallback_result(raw_text, aggregates),
                    aggregates,
                )
    return _apply_report_guardrails(fallback_result(raw_text, aggregates), aggregates)


__all__ = ["generate_report"]
