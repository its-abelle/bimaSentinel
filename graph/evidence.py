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


def tool_result(messages: list, tool: str, expected: dict, anchors: dict | None = None) -> dict | None:
    """The latest successful result of `tool` that has every `expected` value.

    `anchors` are claim identifiers: a result that carries one of these fields must carry the claim's value.
    """
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == tool and (result := _tool_payload(message)) is not None:
            if all(field in result and result[field] == value for field, value in expected.items()) and all(
                field not in result or result[field] == value for field, value in (anchors or {}).items()
            ):
                return result
    return None


def missing_tool_evidence(messages: list, checks: list[tuple[str, str, dict]]) -> list[str]:
    return [label for label, tool, expected in checks if tool_result(messages, tool, expected) is None]


def record_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


# Evidence key -> tools whose results the value is taken from, in order of preference.
EVIDENCE_SOURCES: dict[str, dict[str, tuple[str, ...]]] = {
    "vehicle": {
        "Blacklist": ("lookup_vehicle_blacklist",),
        "Commercial Usage": ("lookup_vehicle_usage",),
        "Depreciation": ("calculate_vehicle_depreciation",),
        "Frequent Transfers": ("lookup_vehicle_ownership_history",),
        "High-Risk Model": ("lookup_high_risk_models",),
        "Market Value": ("lookup_vehicle", "calculate_vehicle_depreciation"),
        "Outstanding Financing": ("lookup_vehicle_financing",),
        "Owner": ("lookup_vehicle_owner", "lookup_vehicle"),
        "Owner Match": ("lookup_vehicle",),
        "Policy Match": ("lookup_vehicle_policy",),
        "Previous Accidents": ("lookup_vehicle_accident_history",),
        "Previous Claims": ("lookup_vehicle_claim_history",),
        "Previous Owners": ("lookup_vehicle_ownership_history",),
        "Recent Transfer": ("lookup_vehicle_ownership_history",),
        "Stolen Vehicle": ("lookup_vehicle_theft_registry",),
        "Vehicle Age": ("calculate_vehicle_age", "lookup_vehicle"),
        "VIN": ("lookup_vehicle",),
        "Write-Off History": ("lookup_vehicle_writeoff_history",),
        "*": ("lookup_vehicle",),
    },
    "policy": {
        "Active Exclusions": ("check_policy_exclusions", "lookup_policy"),
        "Has Exclusions": ("check_policy_exclusions", "lookup_policy"),
        "Claim Near Start": ("check_claim_filing_date",),
        "Coverage Gap": ("check_policy_gap",),
        "Coverage Match": ("check_policy_coverage",),
        "Policy Status": ("validate_policy_status", "lookup_policy"),
        "Premium Paid": ("check_policy_payment",),
        "*": ("lookup_policy",),
    },
    "customer": {
        "KYC Status": ("check_kyc_status",),
        "KYC Verified": ("check_kyc_status",),
        "License Class": ("check_license_validity",),
        "License Expiry Date": ("check_license_validity",),
        "License Valid": ("check_license_validity",),
        "Total Claims": ("check_customer_claims",),
        "Payment Defaults": ("check_payment_history",),
        "Fraud Flag": ("check_fraud_flag",),
        "*": ("lookup_customer",),
    },
    "document": {
        "Name Consistency": ("check_claimant_name_consistency",),
        "Document Age": ("check_document_expiry",),
        "*": ("validate_document_format",),
    },
    "police": {
        "Reporting Delay": ("check_report_date_consistency",),
        "Station Valid": ("validate_reporting_station",),
        "Officer Verified": ("verify_officer_details",),
        "Vehicle Match": ("check_report_vehicle_match",),
        "Customer Match": ("check_report_customer_match",),
        "*": ("verify_police_report",),
    },
    "damage": {
        "Damage Severity": ("assess_damage_severity", "analyze_damage_photo"),
        "Severity": ("assess_damage_severity", "analyze_damage_photo"),
        "Total Loss": ("check_total_loss", "assess_damage_severity"),
        "Repair-to-Value Ratio": ("check_total_loss",),
        "Vehicle Market Value": ("check_total_loss",),
        "Assigned Garage": ("get_garage_details",),
        "Garage Accreditation": ("get_garage_details",),
        "Multiple Quotes": ("compare_garage_quotes",),
        "Quote Variance": ("compare_garage_quotes",),
        "Prior Unrepaired Damage": ("check_prior_damage",),
        "*": ("estimate_repair_cost",),
    },
    "fraud": {
        "Blacklisted": ("check_entity_blacklist",),
        "Entity Blacklisted": ("check_entity_blacklist",),
        "Claim Amount Anomaly": ("cross_reference_claim",),
        "Prior Fraud Cases": ("check_fraud_patterns",),
        "Fraud Case": ("check_fraud_patterns",),
        "*": ("evaluate_fraud_rules",),
    },
}
# Values taken from the claim itself rather than from a tool.
CLAIM_INPUT_KEYS = {"ID Card Number": "claim_submission", "Missing Document": "claim_attachments", "Missing Documents": "claim_attachments"}
REF_FIELDS = ("report_number", "policy_number", "registration_number", "customer_id", "entity_id", "vehicle_reg")
CONFLICT_VALUES = {"mismatch", "no"}


def _sources(domain: str, key: str) -> tuple[str, ...]:
    table = EVIDENCE_SOURCES.get(domain, {})
    if key in table:
        return table[key]
    prefix = next((name for name in table if name != "*" and key.startswith(f"{name} ")), None)
    return table[prefix] if prefix else table.get("*", ())


def _ref(tool: str, result: dict) -> str | None:
    if tool == "validate_document_format":
        number = result.get("normalized_number") or result.get("doc_number")
        return " ".join(str(part) for part in (result.get("doc_type"), number) if part) or None
    if tool == "check_document_expiry":
        return " ".join(str(part) for part in (result.get("doc_type"), result.get("document_date")) if part) or None
    values = [str(result[field]) for field in REF_FIELDS if result.get(field)]
    return " / ".join(dict.fromkeys(values)) or None


def attach_provenance(evidence: list[dict], domain: str, messages: list, anchors: dict | None = None) -> list[dict]:
    """Label each evidence item with its domain, source tool, record reference and status.

    Items that already carry a status were labelled where they were derived and are left as they are.
    Otherwise the source is the latest matching result for this claim's records (`anchors`).
    """
    labelled = []
    for item in evidence:
        item = {**item, "domain": item.get("domain") or domain}
        key = str(item.get("key", ""))
        if "status" not in item:
            source, ref, status = None, None, "unavailable"
            if key in CLAIM_INPUT_KEYS:
                source, ref = CLAIM_INPUT_KEYS[key], str(item.get("value", "")) or None
                status = "missing" if key.startswith("Missing") else "checked"
            else:
                expected = {"doc_type": key} if domain == "document" and key in _DOCUMENT_TYPES else {}
                for tool in _sources(domain, key):
                    if (result := tool_result(messages, tool, expected, anchors)) is not None:
                        source, ref, status = tool, _ref(tool, result), "checked"
                        break
            if status == "checked" and (key.endswith("Match") or key.endswith("Consistency")) \
                    and str(item.get("value", "")).casefold() in CONFLICT_VALUES:
                status = "conflict"
            item |= {"source": source, "ref": ref, "status": status}
        labelled.append(item)
    return labelled


_DOCUMENT_TYPES = {"ID Card", "Police Abstract", "P50 Form", "KRA PIN Certificate", "Driving License"}


ELEVATED_LEVELS = ("HIGH", "CRITICAL")


def require_evidence(result: dict, domain: str, gaps: list[str], messages: list = (),
                     anchors: dict | None = None, known_level: str | None = None) -> dict:
    """Label evidence with its provenance and add `missing` entries for gaps.

    A domain with gaps is UNKNOWN, unless the evidence it did gather already shows HIGH or CRITICAL
    risk (`known_level`, which must not count unchecked items as risk): that severity is kept, and the
    `missing` entries still force manual review.
    """
    evidence = attach_provenance(result.get("evidence", []), domain, list(messages), anchors)
    if not gaps:
        return {**result, "evidence": evidence}
    preserved = known_level if known_level in ELEVATED_LEVELS else None
    if preserved:
        detail = f"{domain.title()} found {preserved} risk and needs review: {'; '.join(gaps)}."
    else:
        detail = f"{domain.title()} needs review: {'; '.join(gaps)}."
    findings_field = "findings_list" if domain == "police" else "findings"
    missing = [
        {"key": f"{domain.title()} evidence requiring review", "value": gap,
         "domain": domain, "source": None, "ref": None, "status": "missing"}
        for gap in gaps
    ]
    risk = {} if preserved else {
        f"{domain}_risk_score": 0,
        f"{domain}_risk_level": "UNKNOWN",
        "recommendation": "WARNING",
        "confidence": 0.0,
    }
    return {
        **result,
        **risk,
        findings_field: [detail, *(finding for finding in result.get(findings_field, []) if finding != detail)],
        "evidence": evidence + missing,
        "summary": detail,
    }


def incomplete_domains(evidence: list[dict]) -> set[str]:
    """Domains with at least one evidence gap."""
    return {item.get("domain") for item in evidence if item.get("status") == "missing" and item.get("domain")}
