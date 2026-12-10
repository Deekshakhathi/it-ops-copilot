"""Lightweight masking for sensitive values before external LLM requests."""

import re
from collections.abc import Mapping
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)")
_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|api[_ -]?key|access[_ -]?token)"
    r"(\s*[:=]\s*)([^\s,;]+)"
)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _mask_phone(match: re.Match[str]) -> str:
    value = match.group(0)
    if _ISO_DATE_RE.fullmatch(value):
        return value
    return "[REDACTED_PHONE]"


def mask_pii(value: Any) -> Any:
    """Recursively mask emails, phone numbers, and key/value secrets."""
    if isinstance(value, str):
        masked = _SECRET_RE.sub(r"\1\2[REDACTED]", value)
        masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", masked)

        def mask_number(match: re.Match[str]) -> str:
            prefix = masked[: match.start()]
            if re.search(r"\b[A-Z]{2,10}-$", prefix, re.IGNORECASE):
                return match.group(0)
            return _mask_phone(match)

        return _PHONE_RE.sub(mask_number, masked)
    if isinstance(value, Mapping):
        return {key: mask_pii(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_pii(item) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_pii(item) for item in value)
    return value
