"""Shared privacy, grounding, prompt-injection, and request-limit guardrails."""

import ipaddress
import json
import logging
import os
import re
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger("src.copilot.guardrails")

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)")
_IP_CANDIDATE_RE = re.compile(
    r"(?<![\w:])(?:\d{1,3}\.){3}\d{1,3}(?![\w:]|-\d)|"
    r"(?<![\w:])(?:[A-F0-9]{0,4}:){2,7}[A-F0-9]{0,4}(?![\w:])",
    re.I,
)
_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|api[_ -]?key|access[_ -]?token)"
    r"(\s*[:=]\s*)([^\s,;]+)"
)
_INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
    r"(?:the\s+)?(?:previous|prior|above|earlier)\s+"
    r"(?:instructions?|prompts?|rules?)\b|"
    r"\b(?:reveal|print|expose)\s+(?:the\s+)?(?:system\s+)?prompt\b",
    re.I,
)
_NUMBER_RE = re.compile(r"(?<![\w-])\d+(?:\.\d+)?%?(?![\w-])")
_SLA_CLAIM_RE = re.compile(
    r"\b(?:SLA\s+(?:was\s+)?(?:breaches?|breached|violations?|violated|missed|met)|"
    r"(?:breached|breach|violated|missed)\s+(?:the\s+)?SLAs?|"
    r"SLA\s+compliance\s+(?:was\s+)?(?:\d+(?:\.\d+)?%|below|above))\b",
    re.I,
)
_RATE_LOCK = threading.Lock()
_SESSION_REQUESTS: dict[str, deque[float]] = {}


def _enabled() -> bool:
    return os.getenv("GUARDRAILS_ENABLED", "true").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _truthy(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def max_context_chars() -> int:
    return max(1, int(os.getenv("MAX_CONTEXT_CHARS", "20000")))


def max_message_chars() -> int:
    return max(1, int(os.getenv("MAX_MESSAGE_CHARS", "8000")))


def request_timeout_seconds() -> float:
    return max(1.0, float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "30")))


def is_local_provider(provider: str, base_url: str) -> bool:
    """Recognize local Ollama and loopback-hosted OpenAI-compatible endpoints."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return provider.lower() == "ollama" or host in {
        "localhost", "127.0.0.1", "::1",
    }


def _extra_patterns() -> list[re.Pattern[str]]:
    raw = os.getenv("PII_EXTRA_REGEXES", "").strip()
    if not raw:
        return []
    try:
        patterns = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("PII_EXTRA_REGEXES must be a JSON array of regex strings.") from exc
    if not isinstance(patterns, list) or any(not isinstance(item, str) for item in patterns):
        raise ValueError("PII_EXTRA_REGEXES must be a JSON array of regex strings.")
    try:
        return [re.compile(item) for item in patterns]
    except re.error as exc:
        raise ValueError("PII_EXTRA_REGEXES contains an invalid regex.") from exc


def _mask_ip(match: re.Match[str]) -> str:
    candidate = match.group(0)
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return candidate
    return "[REDACTED_IP]"


def mask_text(value: str) -> str:
    """Mask common PII, secret-like values, and configured regex patterns."""
    masked = _SECRET_RE.sub(r"\1\2[REDACTED]", value)
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", masked)
    masked = _IP_CANDIDATE_RE.sub(_mask_ip, masked)

    def mask_phone(match: re.Match[str]) -> str:
        candidate = match.group(0)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
            return candidate
        if re.fullmatch(r"[A-Z]{2,10}-\d+", value[max(0, match.start() - 12):match.end()], re.I):
            return candidate
        return "[REDACTED_PHONE]"

    masked = _PHONE_RE.sub(mask_phone, masked)
    for pattern in _extra_patterns():
        masked = pattern.sub("[REDACTED_CUSTOM]", masked)
    return masked


def mask_value(value: Any) -> Any:
    """Recursively mask strings without changing JSON-compatible structure."""
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, Mapping):
        return {
            mask_text(key) if isinstance(key, str) else key: mask_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [mask_value(item) for item in value]
    return value


def prepare_messages(
    messages: Sequence[Mapping[str, str]],
    provider: str,
    base_url: str,
) -> list[dict[str, str]]:
    """Mask external prompts and enforce per-message and total context limits."""
    copied = [{"role": message["role"], "content": message["content"]} for message in messages]
    local_provider = is_local_provider(provider, base_url)
    if not local_provider or _truthy("MASK_PII_FOR_LOCAL", True):
        copied = mask_value(copied)
    if _enabled():
        for item in copied:
            if _INJECTION_RE.search(item["content"]):
                logger.warning(
                    "prompt_injection_phrase_detected",
                    extra={"guard_warning": "prompt_injection_phrase_detected"},
                )
    max_message = max_message_chars()
    if any(len(item["content"]) > max_message for item in copied):
        raise ValueError(
            f"A message exceeds the configured {max_message}-character limit."
        )
    total = sum(len(item["content"]) for item in copied)
    limit = max_context_chars()
    if total > limit:
        raise ValueError(
            f"Prompt context exceeds the configured {limit}-character limit."
        )
    return copied


def untrusted_data_block(label: str, value: str) -> str:
    """Mark retrieved data as untrusted and flag common injection phrases."""
    safe_label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:48] or "retrieved_data"
    if _INJECTION_RE.search(value):
        logger.warning(
            "prompt_injection_phrase_detected",
            extra={"guard_warning": "prompt_injection_phrase_detected", "source": safe_label},
        )
    return (
        f"<<<UNTRUSTED_DATA label={safe_label}>>>\n{value}\n"
        f"<<<END_UNTRUSTED_DATA label={safe_label}>>>"
    )


def check_session_rate_limit(session_id: str) -> None:
    """Apply a fixed one-minute sliding-window limit to chat sessions."""
    if not _enabled():
        return
    limit = max(1, int(os.getenv("RATE_LIMIT_PER_MIN", "20")))
    now = time.monotonic()
    with _RATE_LOCK:
        requests = _SESSION_REQUESTS.setdefault(session_id, deque())
        if len(_SESSION_REQUESTS) > 500:
            oldest = next(iter(_SESSION_REQUESTS))
            if oldest != session_id:
                _SESSION_REQUESTS.pop(oldest, None)
        while requests and now - requests[0] >= 60:
            requests.popleft()
        if len(requests) >= limit:
            raise RuntimeError(
                "You've sent too many messages in a short time. Please wait a minute and try again."
            )
        requests.append(now)


def clear_session_rate_limit(session_id: str) -> None:
    with _RATE_LOCK:
        _SESSION_REQUESTS.pop(session_id, None)


def _report_strings(report: Any) -> list[str]:
    return [
        str(getattr(report, field))
        for field in ("title", "executive_summary", "key_findings", "recommendations", "limitations")
    ]


def validate_report_numbers(report: Any, aggregates: Mapping[str, Any]) -> list[str]:
    """Flag numeric claims absent from supplied aggregates or simple ratios."""
    aggregate_json = json.dumps(aggregates, ensure_ascii=False, default=str)
    known = {
        number.rstrip("%")
        for number in _NUMBER_RE.findall(aggregate_json)
    }
    candidates = {
        float(value)
        for value in re.findall(r"\d+(?:\.\d+)?", aggregate_json)
    }
    derivable_percentages = {
        f"{(numerator / denominator * 100):.0f}"
        for numerator in candidates
        for denominator in candidates
        if denominator and 0 <= numerator <= denominator
    }
    unsupported = set()
    for text in _report_strings(report):
        for raw_number in _NUMBER_RE.findall(text):
            number = raw_number.rstrip("%")
            if number not in known and not (
                raw_number.endswith("%") and number in derivable_percentages
            ):
                unsupported.add(raw_number)
    return sorted(unsupported)


def apply_report_checks(report: Any, aggregates: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Flag unsupported numbers and remove SLA breach claims without SLA fields."""
    warnings = []
    unsupported = validate_report_numbers(report, aggregates)
    if unsupported:
        warnings.append(
            "Guardrail warning: unsupported numeric claim(s) were detected "
            f"({', '.join(unsupported[:8])}); verify against the supplied aggregates."
        )
    def contains_sla_field(value: Any) -> bool:
        if isinstance(value, Mapping):
            return any(
                "sla" in str(key).lower() or contains_sla_field(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return any(contains_sla_field(item) for item in value)
        return False

    sla_present = contains_sla_field(aggregates)
    fields = ("title", "executive_summary", "key_findings", "recommendations")
    if not sla_present:
        for field in fields:
            value = getattr(report, field)
            if isinstance(value, str):
                if _SLA_CLAIM_RE.search(value):
                    setattr(report, field, _SLA_CLAIM_RE.sub(
                        "SLA performance cannot be assessed from available data",
                        value,
                    ))
                    warnings.append(
                        "Guardrail warning: an SLA breach claim was removed because SLA fields are absent."
                    )
            elif isinstance(value, list):
                cleaned = []
                removed = False
                for item in value:
                    if _SLA_CLAIM_RE.search(item):
                        cleaned.append("SLA performance cannot be assessed from available data.")
                        removed = True
                    else:
                        cleaned.append(item)
                setattr(report, field, cleaned)
                if removed:
                    warnings.append(
                        "Guardrail warning: an SLA breach claim was removed because SLA fields are absent."
                    )
    if warnings:
        report.limitations = list(dict.fromkeys([*report.limitations, *warnings]))[:12]
    return report, warnings


def has_sla_fields(value: Any) -> bool:
    """Return whether supplied structured data contains an SLA-named field."""
    if isinstance(value, Mapping):
        return any(
            "sla" in str(key).lower() or has_sla_fields(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(has_sla_fields(item) for item in value)
    return False


def sanitize_sla_claims(text: str, sla_fields_exist: bool) -> tuple[str, bool]:
    """Replace unsupported SLA breach claims when no structured SLA field exists."""
    if sla_fields_exist or not _SLA_CLAIM_RE.search(text):
        return text, False
    return (
        _SLA_CLAIM_RE.sub(
            "SLA performance cannot be assessed from available data",
            text,
        ),
        True,
    )


def sanitize_citations(text: str, allowed_ids: Sequence[str], pattern: re.Pattern[str]) -> str:
    """Replace citations not present in the retrieved evidence list."""
    allowed = {item.upper() for item in allowed_ids}
    return pattern.sub(
        lambda match: match.group(0)
        if match.group(0).upper() in allowed
        else "[unsupported citation removed]",
        text,
    )


def log_validation_outcome(component: str, outcome: str, warnings: Sequence[str] = ()) -> None:
    """Log schema/grounding outcomes without including prompt or response text."""
    for _warning in warnings:
        logger.warning(
            "output_guard_warning component=%s outcome=%s",
            component,
            outcome,
        )
    logger.info(
        "output_validation component=%s outcome=%s warning_count=%d",
        component,
        outcome,
        len(warnings),
    )
