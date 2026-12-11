"""LangGraph agent invocation + SSE streaming service."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import cast

from sqlalchemy import select, update

from backend.db.database import async_session
from backend.db.models import Claim
from graph.main import compiled_main, MainState
from backend.config import settings

logger = logging.getLogger(__name__)


@dataclass
class InvestigationRun:
    events: list[str] = field(default_factory=list)
    updated: asyncio.Event = field(default_factory=asyncio.Event)
    finished: bool = False
    task: asyncio.Task[None] | None = None

    def publish(self, event: str) -> None:
        self.events.append(event)
        self.updated.set()

    async def subscribe(self) -> AsyncGenerator[str, None]:
        last_seen = 0
        while True:
            batch = self.events[last_seen:]
            last_seen += len(batch)
            for event in batch:
                yield event
            if len(self.events) > last_seen:
                continue
            if self.finished:
                return
            self.updated.clear()
            try:
                await asyncio.wait_for(self.updated.wait(), timeout=15)
            except TimeoutError:
                yield ": keep-alive\n\n"


active_runs: dict[str, InvestigationRun] = {}


async def mark_interrupted_runs() -> None:
    async with async_session() as session:
        await session.execute(update(Claim).where(Claim.status == "investigating").values(status="failed"))
        await session.commit()


async def stop_active_runs() -> None:
    tasks = [run.task for run in active_runs.copy().values() if run.task is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    active_runs.clear()


def launch_investigation(claim: dict) -> None:
    claim_id = claim["id"]
    run = InvestigationRun()
    active_runs[claim_id] = run
    run.task = asyncio.create_task(_drive_investigation(claim, run))


async def _drive_investigation(claim: dict, run: InvestigationRun) -> None:
    claim_id = claim["id"]
    try:
        async with asyncio.timeout(settings.INVESTIGATION_TIMEOUT_SECONDS):
            async for event in run_investigation(claim):
                run.publish(event)
    except Exception:
        logger.exception("Investigation failed for claim %s", claim_id)
        try:
            async with async_session() as session:
                await session.execute(
                    update(Claim)
                    .where(Claim.id == claim_id, Claim.status == "investigating")
                    .values(status="failed")
                )
                await session.commit()
        except Exception:
            logger.exception("Could not save failure for claim %s", claim_id)
        run.publish(_sse("error", {"claim_id": claim_id, "error": "Investigation failed. You can retry from this claim."}))
    finally:
        run.finished = True
        run.updated.set()
        if active_runs.get(claim_id) is run:
            active_runs.pop(claim_id)


async def stream_claim_status(claim_id: str, status: str) -> AsyncGenerator[str, None]:
    run = active_runs.get(claim_id)
    if run is not None:
        async for event in run.subscribe():
            yield event
    elif status in ("completed", "finalized", "decision_pending"):
        yield _sse("complete", {"claim_id": claim_id, "status": status})
    else:
        # The run may have completed since the route read the claim.
        async with async_session() as session:
            current_status = await session.scalar(select(Claim.status).where(Claim.id == claim_id))
        if current_status in ("completed", "finalized", "decision_pending"):
            yield _sse("complete", {"claim_id": claim_id, "status": current_status})
        else:
            yield _sse("error", {"claim_id": claim_id, "error": "There is no active investigation for this claim."})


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


async def run_investigation(claim: dict) -> AsyncGenerator[str, None]:
    """Run the LangGraph investigation and yield SSE-formatted events."""
    state = _build_main_state(claim)
    claim_id = claim["id"]
    status = claim.get("status")
    if status in ("completed", "finalized"):
        yield _sse("complete", {"claim_id": claim_id, "status": status})
        return

    yield _sse("status", {"claim_id": claim_id, "status": "investigating"})

    root_run_id = None
    final_state = None
    async for event in compiled_main.astream_events(
        state,
        version="v2",
        config={"recursion_limit": settings.MAX_RECURSION_LIMIT},
    ):
        kind = event.get("event", "")
        name = event.get("name", "")
        parents = event["parent_ids"]

        if not parents:
            if kind == "on_chain_start":
                root_run_id = event["run_id"]
            elif kind == "on_chain_end" and event["run_id"] == root_run_id:
                final_state = event["data"].get("output")
        elif parents == [root_run_id]:
            if kind == "on_chain_start":
                yield _sse("node_start", {"node": name})
            elif kind == "on_chain_end":
                yield _sse("node_end", {"node": name})

    if not isinstance(final_state, dict):
        raise RuntimeError("The investigation finished without a result.")

    async with async_session() as session:
        result = await session.execute(select(Claim).where(Claim.id == claim_id))
        db_claim = result.scalar_one_or_none()
        if db_claim:
            _update_claim_from_state(db_claim, cast(MainState, final_state))
            db_claim.status = "completed"
            await session.commit()

    yield _sse("complete", {"claim_id": claim_id, "status": "completed"})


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
        "document_id_number", "document_risk_score", "document_risk_level",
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
