"""Require claim-linked tool evidence before treating a domain risk as assessed."""

import json
from datetime import date

from langchain_core.messages import ToolMessage


def _tool_payload(message: ToolMessage) -> dict | None:
    if message.status == "error":
        return None
    try:
        result = json.loads(message.content)
    except (ValueError, TypeError):
        return None
    return result if isinstance(result, dict) and not result.get("error") else None


def matching_evidence_messages(messages: list, anchors: dict) -> list[ToolMessage]:
    matched = []
    for message in messages:
        if isinstance(message, ToolMessage) and (result := _tool_payload(message)) is not None:
            if all(field not in result or result[field] == value for field, value in anchors.items()):
                matched.append(message)
    return matched


def tool_result(messages: list, tool: str, expected: dict) -> dict | None:
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == tool and (result := _tool_payload(message)) is not None:
            if all(field in result and result[field] == value for field, value in expected.items()):
                return result
    return None


def missing_tool_evidence(messages: list, checks: list[tuple[str, str, dict]]) -> list[str]:
    return [label for label, tool, expected in checks if tool_result(messages, tool, expected) is None]


def record_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


def require_evidence(result: dict, domain: str, gaps: list[str]) -> dict:
    if not gaps:
        return result
    detail = f"{domain.title()} needs review: {'; '.join(gaps)}."
    findings_field = "findings_list" if domain == "police" else "findings"
    return {
        **result,
        f"{domain}_risk_score": 0,
        f"{domain}_risk_level": "UNKNOWN",
        "recommendation": "WARNING",
        "confidence": 0.0,
        findings_field: [detail],
        "evidence": [{"key": f"{domain.title()} evidence requiring review", "value": gaps}],
        **({"findings": ""} if domain == "police" else {"summary": detail}),
    }
