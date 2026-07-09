"""LangGraph agent invocation + SSE streaming service."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator

from graph.main import compiled_main, MainState
from backend.config import settings


def _build_main_state(claim: dict) -> MainState:
    return {
        "claim_id": claim.get("id", ""),
        "vehicle_registration": claim.get("vehicle_registration", ""),
        "customer_id": claim.get("customer_id", ""),
        "policy_number": claim.get("policy_number", ""),
        "documents_submitted": claim.get("documents_submitted", []),
        "police_report_number": claim.get("police_report_number", ""),
        "incident_date": claim.get("incident_date", ""),
        "damage_description": claim.get("damage_description", ""),
        "claim_amount": claim.get("claim_amount", 0.0),
        "customer_name": claim.get("customer_name", ""),
        "customer_email": claim.get("customer_email", ""),
        "customer_phone": claim.get("customer_phone", ""),
        "uploaded_document_paths": claim.get("uploaded_document_paths", []),
        "uploaded_document_types": claim.get("uploaded_document_types", []),
        # accumulators — LangGraph operator.add handles the rest
        "findings": [],
        "evidence": [],
    }


def _serialize(obj):
    """Best-effort JSON-serializable converter."""
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(i) for i in obj]
    return str(obj)


async def run_investigation(claim: dict) -> AsyncGenerator[str, None]:
    """Run the LangGraph investigation and yield SSE-formatted events."""
    from sqlalchemy import select
    from backend.db.database import async_session
    from backend.db.models import Claim

    state = _build_main_state(claim)
    claim_id = claim["id"]

    yield _sse("status", {"claim_id": claim_id, "status": "investigating"})

    try:
        async for event in compiled_main.astream_events(
            state,
            version="v2",
            config={"recursion_limit": settings.MAX_RECURSION_LIMIT},
        ):
            kind = event.get("event", "")
            name = event.get("name", "")
            data = event.get("data", {})

            if kind == "on_chain_start":
                yield _sse("node_start", {"node": name})
            elif kind == "on_chain_end":
                yield _sse("node_end", {"node": name})
            elif kind == "on_tool_start":
                yield _sse("tool_start", {
                    "node": data.get("langgraph_node", ""),
                    "tool": name,
                    "input": _serialize(data.get("input", {})),
                })
            elif kind == "on_tool_end":
                output = data.get("output", "")
                if isinstance(output, str):
                    try:
                        output = json.loads(output)
                    except (json.JSONDecodeError, TypeError):
                        pass
                yield _sse("tool_end", {
                    "node": data.get("langgraph_node", ""),
                    "tool": name,
                    "output": _serialize(output),
                })
            elif kind == "on_chat_model_stream":
                chunk = data.get("chunk", "")
                if chunk:
                    content = getattr(chunk, "content", "") or ""
                    if content:
                        yield _sse("llm_token", {"token": content})

        # --- After agent completes, persist final state to DB ---
        # Re-invoke synchronously to get the final output (the stream above
        # already ran the graph; we need the result state).
        final_state = compiled_main.invoke(
            state,
            config={"recursion_limit": settings.MAX_RECURSION_LIMIT},
        )

        async with async_session() as session:
            result = await session.execute(select(Claim).where(Claim.id == claim_id))
            db_claim = result.scalar_one_or_none()
            if db_claim:
                _update_claim_from_state(db_claim, final_state)
                db_claim.status = "completed"
                await session.commit()

                # Dispatch SMS via Africa's Talking (sandbox)
                if db_claim.send_sms and db_claim.sms_body and db_claim.customer_phone:
                    from backend.services.sms_service import dispatch_sms
                    await dispatch_sms(
                        phone=db_claim.customer_phone,
                        message=db_claim.sms_body,
                    )

        yield _sse("complete", {"claim_id": claim_id, "status": "completed"})

    except Exception as exc:
        yield _sse("error", {"claim_id": claim_id, "error": str(exc)})


def _update_claim_from_state(db_claim, state: MainState):
    """Map MainState fields back onto the ORM model."""
    direct_fields = [
        "vehicle_verified", "registration_valid", "policy_vehicle_match",
        "owner_matches", "vehicle_age", "market_value", "estimated_original_value",
        "depreciation_percentage", "previous_claims", "previous_accidents",
        "previous_owners", "writeoff_history", "outstanding_financing",
        "commercial_usage", "high_risk_model", "blacklisted", "stolen",
        "vehicle_risk_score", "vehicle_risk_level", "make", "model", "manufacture_year",
        "policy_found", "policy_type", "policy_status", "insurance_company",
        "coverage_match", "policy_active", "premium_paid", "premium_amount",
        "excess_amount", "policy_start_date", "policy_end_date",
        "claim_filing_date", "claim_near_start", "coverage_gap",
        "policy_risk_score", "policy_risk_level",
        "customer_found", "full_name", "id_number", "phone", "email",
        "occupation", "customer_since", "kyc_verified", "license_valid",
        "license_class", "license_expiry_date", "claim_count_total",
        "claim_frequency", "has_fraud_flag", "fraud_flag_reason",
        "payment_defaults", "payment_history", "total_premium_paid",
        "customer_risk_score", "customer_risk_level",
        "docs_submitted", "id_valid", "police_abstract_valid", "p50_form_valid",
        "kra_pin_valid", "driving_license_valid", "claimant_name_consistent",
        "all_docs_age_valid",
        "document_risk_score", "document_risk_level",
        "report_found", "report_valid", "report_number", "incident_type",
        "report_date", "days_between_incident_and_report", "date_gap_acceptable",
        "reporting_station", "station_valid", "officer_name", "officer_badge",
        "officer_verified", "report_matches_vehicle", "report_matches_customer",
        "police_risk_score", "police_risk_level", "police_report_findings_text",
        "damage_assessed", "severity", "estimated_repair_cost",
        "vehicle_market_value", "repair_to_value_ratio", "is_total_loss",
        "repair_time_days", "garage_name", "garage_accreditation",
        "multiple_quotes", "quote_variance_pct", "has_prior_unrepaired_damage",
        "damage_risk_score", "damage_risk_level",
        "entity_blacklisted", "blacklist_reason",
        "total_rule_weight", "fraud_risk_score", "fraud_risk_level",
        "overall_risk_score", "overall_risk_level", "override_reason",
        "final_recommendation", "recommendation_category", "rationale",
        "settlement_amount", "settlement_currency",
        "email_subject", "sms_body", "send_email", "send_sms",
    ]
    for field in direct_fields:
        if field in state:
            setattr(db_claim, field, state[field])

    # JSON / Text fields
    _set_json(db_claim, "active_exclusions", state)
    _set_json(db_claim, "coverage_limits", state)
    _set_json(db_claim, "expired_docs", state)
    _set_json(db_claim, "missing_docs", state)
    _set_json(db_claim, "field_inconsistencies", state)
    _set_json(db_claim, "fraud_cases_found", state)
    _set_json(db_claim, "applicable_rules", state)
    _set_json(db_claim, "risk_rule_matches", state)
    _set_json(db_claim, "parts_required", state)
    _set_json(db_claim, "breakdown", state)
    _set_json(db_claim, "conditions", state)
    _set_json(db_claim, "actions", state)
    _set_json(db_claim, "channels", state)
    _set_json(db_claim, "findings", state)
    _set_json(db_claim, "evidence", state)

    if "email_body" in state:
        db_claim.email_body = state.get("email_body", "")
    if "email_subject" in state:
        db_claim.email_subject = state.get("email_subject", "")

    # TODO: Dispatch email via backend email gateway (e.g., SMTP, SendGrid)
    #       - If db_claim.send_email and db_claim.email_body:
    #           dispatch_email(to=db_claim.customer_email,
    #                          subject=db_claim.email_subject,
    #                          body=db_claim.email_body)


def _set_json(db_claim, field: str, state: MainState):
    if field in state:
        setattr(db_claim, field, list(state[field]) if isinstance(state[field], (list, tuple)) else state[field])


def _sse(event: str, data: dict) -> str:
    return f"data: {json.dumps({'event': event, 'data': data}, default=str)}\n\n"
