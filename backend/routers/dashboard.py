from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import current_officer
from backend.db.database import get_db
from backend.db.models import Claim, ClaimEvent, Officer
from backend.schemas.claim import ClaimListSummary, DecisionCreate
from backend.services.sms_service import notify_customer

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"], dependencies=[Depends(current_officer)])

DECISION_SMS = {
    "APPROVE": "Your claim has been approved.",
    "REJECT": "Your claim has been rejected. Please contact your insurer for details.",
    "CONDITIONAL": "Your claim has been approved subject to conditions. Please contact your insurer for details.",
}


MIN_DECISION_NOTES = 20
NOTES_REQUIRED_RISK = ("UNKNOWN", "HIGH", "CRITICAL")
DECIDABLE_STATUSES = ("completed", "decision_pending")


def notes_requirement(decision: str, recommendation: str, risk_level: str) -> str | None:
    """Return why this decision needs a written justification, if it does."""
    if decision == "REJECT":
        return "a rejection"
    if decision == "CONDITIONAL":
        return "a conditional approval; state the conditions"
    if decision == "APPROVE" and recommendation == "MANUAL_REVIEW":
        return "an approval of a claim routed to manual review"
    if (risk_level or "UNKNOWN") in NOTES_REQUIRED_RISK:
        return f"a claim with {(risk_level or 'UNKNOWN').lower()} overall risk"
    return None


def _same_decision(saved, body: DecisionCreate, reviewer: str) -> bool:
    """Whether the claim already holds exactly this officer's decision on this investigation.

    `saved` is a claim row or a selected row with the same attribute names; `reviewer` is a username.
    """
    return (
        saved.status == "finalized"
        and saved.human_decision == body.decision
        and (saved.human_decision_notes or "") == body.notes
        and saved.investigation_id == body.investigation_id
        and saved.human_decision_by == reviewer
    )


async def _saved_decision(db: AsyncSession, claim_id: str):
    """Re-read the decision columns in a fresh transaction, as plain values rather than ORM state."""
    result = await db.execute(
        select(Claim.status, Claim.human_decision, Claim.human_decision_notes, Claim.investigation_id,
               Claim.human_decision_by).where(Claim.id == claim_id)
    )
    return result.one_or_none()


@router.get("/claims", response_model=list[ClaimListSummary])
async def dashboard_claims(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Claim).order_by(Claim.created_at.desc()))
    return result.scalars().all()


async def _investigation_event_id(db: AsyncSession, claim_id: str, investigation_id: str) -> int | None:
    events = await db.execute(
        select(ClaimEvent)
        .where(ClaimEvent.claim_id == claim_id, ClaimEvent.event_type == "investigation_completed")
        .order_by(ClaimEvent.id.desc())
    )
    return next((event.id for event in events.scalars() if (event.payload or {}).get("investigation_id") == investigation_id), None)


@router.post("/claims/{claim_id}/decision")
async def make_decision(
    claim_id: str,
    body: DecisionCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    officer: Officer = Depends(current_officer),
):
    # Plain values: a rollback below expires every ORM object in this session, including the officer.
    reviewer = {"username": officer.username, "display_name": officer.display_name, "role": officer.role}
    claim = await db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    if claim.status == "finalized":
        if _same_decision(claim, body, reviewer["username"]):
            # A repeated submission of the saved decision succeeds without a new audit event.
            return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
        raise HTTPException(status_code=409, detail="A decision has already been recorded for this claim.")
    if claim.status not in DECIDABLE_STATUSES:
        raise HTTPException(status_code=409, detail="Claim must be in 'completed' status to decide")
    if claim.investigation_id != body.investigation_id:
        raise HTTPException(status_code=409, detail="The claim has a newer investigation. Reload it before deciding.")
    reason = notes_requirement(body.decision, claim.final_recommendation, claim.overall_risk_level)
    if reason and len(body.notes) < MIN_DECISION_NOTES:
        raise HTTPException(
            status_code=422,
            detail=f"Notes of at least {MIN_DECISION_NOTES} characters are required for {reason}.",
        )

    message = f"BimaSentinel: {DECISION_SMS[body.decision]}"
    reviewed_recommendation, reviewed_risk = claim.final_recommendation, claim.overall_risk_level
    investigation_event_id = await _investigation_event_id(db, claim_id, body.investigation_id)
    try:
        # Only the snapshot the officer reviewed may be finalized: same investigation, status and routing.
        result = await db.execute(
            update(Claim)
            .where(
                Claim.id == claim_id,
                Claim.status.in_(DECIDABLE_STATUSES),
                Claim.investigation_id == body.investigation_id,
                Claim.final_recommendation.is_not_distinct_from(reviewed_recommendation),
                Claim.overall_risk_level.is_not_distinct_from(reviewed_risk),
            )
            .values(
                human_decision=body.decision,
                human_decision_notes=body.notes,
                human_decision_at=datetime.now(UTC).replace(tzinfo=None),
                human_decision_by=reviewer["username"],
                sms_body=message,
                status="finalized",
            )
            .returning(
                Claim.send_sms, Claim.customer_phone, Claim.investigation_id, Claim.final_recommendation,
                Claim.overall_risk_level, Claim.overall_risk_score,
            )
        )
        decided = result.one_or_none()
        if decided is not None:
            db.add(ClaimEvent(
                claim_id=claim_id,
                event_type="decision_recorded",
                actor=reviewer["username"],
                payload={
                    "decision": body.decision,
                    "notes": body.notes,
                    "officer": reviewer,
                    "investigation_id": decided.investigation_id,
                    "investigation_event_id": investigation_event_id,
                    "recommendation": decided.final_recommendation,
                    "overall_risk_level": decided.overall_risk_level,
                    "overall_risk_score": decided.overall_risk_score,
                },
            ))
            await db.commit()
    except OperationalError:
        # A concurrent writer held the database past its busy timeout; judge by what was saved.
        decided = None
    if decided is None:
        # Another request changed the claim first. Its saved decision decides between replay and conflict.
        await db.rollback()
        saved = await _saved_decision(db, claim_id)
        if saved is not None and _same_decision(saved, body, reviewer["username"]):
            return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
        raise HTTPException(status_code=409, detail="The claim changed while you were deciding. Reload it and review again.")

    if decided.send_sms and decided.customer_phone:
        background_tasks.add_task(notify_customer, decided.customer_phone, message)

    return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
