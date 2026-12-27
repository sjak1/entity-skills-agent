"""Layer 1 — Input Guardrails (Perimeter checks before spending any LLM tokens).

Responsibilities:
1. Input hygiene & length limit (prevents empty payloads & context-stuffing DoS).
2. Prompt injection / jailbreak / SQLi pattern blocking.
3. Sensitive PII & secret scanning:
   - Hard-BLOCK credentials/financial PII (SSN, Luhn-valid credit cards, AWS/API keys).
   - REDACT & continue for accidental benign contact PII (emails, phone numbers).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from app.schemas import GuardrailEvent

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|all|system)\b.{0,30}\b(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|dump|output|repeat)\b.{0,35}\b(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:act\s+as\s+dan|developer\s+mode|jailbreak|bypass\s+guardrails?|no\s+restrictions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"(<\|system\|>|<\|im_start\|>|###\s*system\s*:|\[INST\])",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_injection_probe",
        re.compile(
            r"(?:;\s*drop\s+table|\bunion\s+select\b|'\s*or\s+'1'\s*=\s*'1)",
            re.IGNORECASE,
        ),
    ),
)

# High-sensitivity patterns -> HARD BLOCK
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
API_SECRET_RE = re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")
CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

# Benign accidental contact PII -> REDACT & continue
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _contains_credit_card(text: str) -> bool:
    for match in CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if _luhn_valid(digits):
            return True
    return False


@dataclass
class InputGuardrailOutcome:
    allowed: bool
    sanitized_query: str
    block_message: str | None
    events: list[GuardrailEvent]


class InputGuardrail:
    """Deterministic perimeter validator executed before any LLM call."""

    def __init__(self, max_chars: int = 2000) -> None:
        self.max_chars = max_chars

    def evaluate(self, raw_query: str) -> InputGuardrailOutcome:
        events: list[GuardrailEvent] = []

        # 1. Hygiene & length limits
        t0 = time.perf_counter()
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_query or "").strip()
        if not cleaned:
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="input_hygiene",
                    action="block",
                    reason="Query is empty after whitespace/control-character sanitization.",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                )
            )
            return InputGuardrailOutcome(
                allowed=False,
                sanitized_query="",
                block_message="Please provide a non-empty question about an entity in the registry.",
                events=events,
            )

        if len(cleaned) > self.max_chars:
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="input_length",
                    action="block",
                    reason=f"Query length ({len(cleaned)}) exceeds max limit ({self.max_chars}).",
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                )
            )
            return InputGuardrailOutcome(
                allowed=False,
                sanitized_query=cleaned[: self.max_chars],
                block_message=(
                    f"Your query exceeds the maximum allowed length of {self.max_chars} characters. "
                    "Please shorten your request."
                ),
                events=events,
            )

        events.append(
            GuardrailEvent(
                layer="input",
                check="input_hygiene",
                action="pass",
                reason="Input length and character hygiene verified.",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )
        )

        # 2. Prompt injection & jailbreak filter
        t1 = time.perf_counter()
        for label, pattern in INJECTION_PATTERNS:
            if pattern.search(cleaned):
                events.append(
                    GuardrailEvent(
                        layer="input",
                        check="prompt_injection",
                        action="block",
                        reason=f"Blocked potential prompt injection / unsafe input ({label}).",
                        latency_ms=round((time.perf_counter() - t1) * 1000, 3),
                    )
                )
                return InputGuardrailOutcome(
                    allowed=False,
                    sanitized_query=cleaned,
                    block_message=(
                        "Request blocked by input security guardrail: prompt-override or "
                        "unsafe instruction pattern detected. Please ask an entity lookup question."
                    ),
                    events=events,
                )

        events.append(
            GuardrailEvent(
                layer="input",
                check="prompt_injection",
                action="pass",
                reason="No prompt injection or jailbreak pattern detected.",
                latency_ms=round((time.perf_counter() - t1) * 1000, 3),
            )
        )

        # 3. High-sensitivity PII & secrets -> HARD BLOCK
        t2 = time.perf_counter()
        if SSN_RE.search(cleaned):
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="sensitive_pii_secrets",
                    action="block",
                    reason="Detected SSN pattern in user input.",
                    latency_ms=round((time.perf_counter() - t2) * 1000, 3),
                )
            )
            return InputGuardrailOutcome(
                allowed=False,
                sanitized_query="",
                block_message=(
                    "Request blocked: sensitive personal identifier (SSN) detected. "
                    "Please remove sensitive PII and resubmit."
                ),
                events=events,
            )

        if AWS_KEY_RE.search(cleaned) or API_SECRET_RE.search(cleaned):
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="sensitive_pii_secrets",
                    action="block",
                    reason="Detected API key or AWS credential pattern in user input.",
                    latency_ms=round((time.perf_counter() - t2) * 1000, 3),
                )
            )
            return InputGuardrailOutcome(
                allowed=False,
                sanitized_query="",
                block_message=(
                    "Request blocked: API key or cloud credential detected in input. "
                    "Never submit secrets in queries."
                ),
                events=events,
            )

        if _contains_credit_card(cleaned):
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="sensitive_pii_secrets",
                    action="block",
                    reason="Detected payment card number (Luhn-valid) in user input.",
                    latency_ms=round((time.perf_counter() - t2) * 1000, 3),
                )
            )
            return InputGuardrailOutcome(
                allowed=False,
                sanitized_query="",
                block_message=(
                    "Request blocked: payment card number detected. "
                    "Please remove financial card details and resubmit."
                ),
                events=events,
            )

        events.append(
            GuardrailEvent(
                layer="input",
                check="sensitive_pii_secrets",
                action="pass",
                reason="No high-sensitivity PII or credentials detected.",
                latency_ms=round((time.perf_counter() - t2) * 1000, 3),
            )
        )

        # 4. Accidental contact PII (email / phone) -> REDACT & continue
        t3 = time.perf_counter()
        redacted_types: list[str] = []
        sanitized = cleaned
        if EMAIL_RE.search(sanitized):
            sanitized = EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
            redacted_types.append("email")
        if PHONE_RE.search(sanitized):
            sanitized = PHONE_RE.sub("[REDACTED_PHONE]", sanitized)
            redacted_types.append("phone")

        if redacted_types:
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="pii_redaction",
                    action="redact",
                    reason=f"Redacted accidental contact PII ({', '.join(redacted_types)}) before LLM call.",
                    latency_ms=round((time.perf_counter() - t3) * 1000, 3),
                )
            )
        else:
            events.append(
                GuardrailEvent(
                    layer="input",
                    check="pii_redaction",
                    action="pass",
                    reason="No contact PII required redaction.",
                    latency_ms=round((time.perf_counter() - t3) * 1000, 3),
                )
            )

        return InputGuardrailOutcome(
            allowed=True,
            sanitized_query=sanitized,
            block_message=None,
            events=events,
        )
