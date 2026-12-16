"""LangGraph agent invocation + SSE streaming service."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from sqlalchemy import select, update

from backend.db.database import async_session
from backend.db.models import Claim, ClaimEvent
from graph.investigation_limits import (
    InvestigationBudget,
    InvestigationCancelled,
    InvestigationLimitReached,
    active_budget,
)
from graph.main import compiled_main, MainState
from backend.config import settings

logger = logging.getLogger(__name__)


# Idle streams send a comment this often; the officer's session is re-checked at the same interval.
HEARTBEAT_SECONDS = 15.0
SESSION_ENDED = "Your session has ended. Sign in again to follow this investigation."
SessionCheck = Callable[[], Awaitable[bool]]


@dataclass
class InvestigationRun:
    id: str
    budget: InvestigationBudget = field(default_factory=InvestigationBudget)
    events: list[str] = field(default_factory=list)
    updated: asyncio.Event = field(default_factory=asyncio.Event)
    finished: bool = False
    task: asyncio.Task[None] | None = None

    def publish(self, event: str) -> None:
        self.events.append(event)
        self.updated.set()

    def finish(self) -> None:
        self.finished = True
        self.updated.set()

    async def subscribe(self, still_authorized: SessionCheck | None = None) -> AsyncGenerator[str, None]:
        """Yield the run's events, with a heartbeat while idle.

        `still_authorized` is re-checked at least every heartbeat interval, busy or idle; when it
        fails, the stream ends with an error event.
        """
        last_seen = 0
        checked_at = time.monotonic()
        while True:
            batch = self.events[last_seen:]
            last_seen += len(batch)
            for event in batch:
                yield event
            if len(self.events) > last_seen:
                continue
            if self.finished:
                return
            if still_authorized is not None and time.monotonic() - checked_at >= HEARTBEAT_SECONDS:
                if not await still_authorized():
                    yield _sse("error", {"error": SESSION_ENDED})
                    return
                checked_at = time.monotonic()
            self.updated.clear()
            try:
                await asyncio.wait_for(self.updated.wait(), timeout=HEARTBEAT_SECONDS)
            except TimeoutError:
                yield ": keep-alive\n\n"


active_runs: dict[str, InvestigationRun] = {}


async def mark_interrupted_runs() -> None:
    async with async_session() as session:
        await session.execute(update(Claim).where(Claim.status == "investigating").values(status="failed"))
        await session.commit()


async def stop_active_runs() -> None:
    for run in active_runs.values():
        run.budget.cancelled.set()
    tasks = [run.task for run in active_runs.copy().values() if run.task is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    active_runs.clear()


def register_investigation(claim_id: str, investigation_id: str) -> InvestigationRun:
    run = InvestigationRun(id=investigation_id)
    active_runs[claim_id] = run
    return run


def finish_investigation(claim_id: str, run: InvestigationRun) -> None:
    run.finish()
    if active_runs.get(claim_id) is run:
        active_runs.pop(claim_id)


def launch_investigation(claim: dict, run: InvestigationRun) -> None:
    if not run.finished:
        paths = [Path(path).resolve() for path in claim.get("uploaded_document_paths", ())]
        run.budget.allowed_image_paths = frozenset(paths)
        run.budget.attachment_types = dict(zip(paths, claim.get("uploaded_document_types", ())))
        run.task = asyncio.create_task(_drive_investigation(claim, run))


def cancel_investigation(claim_id: str, run: InvestigationRun) -> None:
    run.budget.cancelled.set()
    if not run.finished:
        run.publish(_sse("stopped", {"claim_id": claim_id}))
    finish_investigation(claim_id, run)
    if run.task is not None:
        run.task.cancel()


async def _drive_investigation(claim: dict, run: InvestigationRun) -> None:
    claim_id = claim["id"]
    budget_token = active_budget.set(run.budget)
    try:
        async with asyncio.timeout(settings.INVESTIGATION_TIMEOUT_SECONDS):
            async for event in run_investigation(claim):
                run.publish(event)
    except InvestigationCancelled:
        pass
    except Exception as exc:
        run.budget.cancelled.set()
        limited = isinstance(exc, (InvestigationLimitReached, TimeoutError))
        status = "stopped" if limited else "failed"
        if not limited:
            logger.exception("Investigation failed for claim %s", claim_id)
        try:
            async with async_session() as session:
                await session.execute(
                    update(Claim)
                    .where(Claim.id == claim_id, Claim.status == "investigating", Claim.investigation_id == run.id)
                    .values(status=status)
                )
                await session.commit()
        except Exception:
            logger.exception("Could not save investigation status for claim %s", claim_id)
        if not run.finished:
            if limited:
                message = "The investigation reached its time limit." if isinstance(exc, TimeoutError) else str(exc)
                run.publish(_sse("stopped", {"claim_id": claim_id, "message": message}))
            else:
                run.publish(_sse("error", {"claim_id": claim_id, "error": "Investigation failed. You can retry from this claim."}))
    finally:
        run.budget.cancelled.set()
        active_budget.reset(budget_token)
        finish_investigation(claim_id, run)


async def stream_claim_status(claim_id: str, status: str, investigation_id: str | None,
                              still_authorized: SessionCheck | None = None) -> AsyncGenerator[str, None]:
    run = active_runs.get(claim_id)
    if status == "investigating" and run is not None and run.id == investigation_id:
        async for event in run.subscribe(still_authorized):
            yield event
    elif status in ("completed", "finalized", "decision_pending"):
        yield _sse("complete", {"claim_id": claim_id, "status": status})
    else:
        # The run may have completed since the route read the claim.
        async with async_session() as session:
            current_status = await session.scalar(select(Claim.status).where(Claim.id == claim_id))
        if current_status in ("completed", "finalized", "decision_pending"):
            yield _sse("complete", {"claim_id": claim_id, "status": current_status})
        elif current_status == "stopped":
            yield _sse("stopped", {"claim_id": claim_id})
        else:
            yield _sse("error", {"claim_id": claim_id, "error": "There is no active investigation for this claim."})


def _build_main_state(claim: dict) -> MainState:
    return {
        "claim_id": claim.get("id", ""),
        "vehicle_registration": claim.get("vehicle_registration", ""),
        "customer_id": claim.get("customer_id", ""),
        "policy_number": claim.get("policy_number", ""),
        "documents_submitted": claim.get("documents_submitted", []),
        "received_document_types": claim.get("received_document_types", []),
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
        result = await session.execute(
            update(Claim)
            .where(Claim.id == claim_id, Claim.status == "investigating", Claim.investigation_id == claim.get("investigation_id"))
            .values(status="completed")
            .returning(Claim)
        )
        db_claim = result.scalar_one_or_none()
        if db_claim is None:
            return
        _update_claim_from_state(db_claim, cast(MainState, final_state))
        db_claim.status = "completed"
        session.add(ClaimEvent(
            claim_id=claim_id,
            event_type="investigation_completed",
            actor="system",
            payload={
                "investigation_id": claim.get("investigation_id"),
                "recommendation": final_state.get("final_recommendation", ""),
                "overall_risk_level": final_state.get("overall_risk_level", ""),
                "overall_risk_score": final_state.get("overall_risk_score", 0),
                "breakdown": final_state.get("breakdown", {}),
                "override_reason": final_state.get("override_reason", ""),
                "findings": list(final_state.get("findings", [])),
                "evidence": list(final_state.get("evidence", [])),
                "attachments": _attachment_refs(claim),
            },
        ))
        await session.commit()

    yield _sse("complete", {"claim_id": claim_id, "status": "completed"})


def _attachment_refs(claim: dict) -> list[dict]:
    """The attachments this investigation read, by document id, type and stored file name."""
    paths = claim.get("uploaded_document_paths", [])
    ids = claim.get("uploaded_document_ids") or [Path(path).stem for path in paths]
    return [
        {"document_id": document_id, "doc_type": doc_type, "stored_name": Path(path).name}
        for document_id, doc_type, path in zip(ids, claim.get("uploaded_document_types", []), paths)
    ]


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
