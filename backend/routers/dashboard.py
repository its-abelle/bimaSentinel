from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.database import get_db
from backend.db.models import Claim, ClaimEvent
from backend.schemas.claim import ClaimListSummary, DecisionCreate
from backend.services.sms_service import notify_customer

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])

DECISION_SMS = {
    "APPROVE": "Your claim has been approved.",
    "REJECT": "Your claim has been rejected. Please contact your insurer for details.",
    "CONDITIONAL": "Your claim has been approved subject to conditions. Please contact your insurer for details.",
}


MIN_DECISION_NOTES = 20
NOTES_REQUIRED_RISK = ("UNKNOWN", "HIGH", "CRITICAL")


def notes_requirement(decision: str, recommendation: str, risk_level: str) -> str | None:
    """Return why this decision needs a written justification, if it does."""
    if decision == "REJECT":
        return "a rejection"
    if decision == "APPROVE" and recommendation == "MANUAL_REVIEW":
        return "an approval of a claim routed to manual review"
    if (risk_level or "UNKNOWN") in NOTES_REQUIRED_RISK:
        return f"a claim with {(risk_level or 'UNKNOWN').lower()} overall risk"
    return None


def _is_replay(claim: Claim, body: DecisionCreate) -> bool:
    # A repeated submission of the saved decision succeeds without a new audit event.
    return claim.status == "finalized" and claim.human_decision == body.decision and claim.human_decision_notes == body.notes


@router.get("/claims", response_model=list[ClaimListSummary])
async def dashboard_claims(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Claim).order_by(Claim.created_at.desc()))
    return result.scalars().all()


@router.post("/claims/{claim_id}/decision")
async def make_decision(
    claim_id: str,
    body: DecisionCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    claim = await db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    if _is_replay(claim, body):
        return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
    reason = notes_requirement(body.decision, claim.final_recommendation, claim.overall_risk_level)
    if reason and len(body.notes) < MIN_DECISION_NOTES:
        raise HTTPException(
            status_code=422,
            detail=f"Notes of at least {MIN_DECISION_NOTES} characters are required for {reason}.",
        )

    message = f"BimaSentinel: {DECISION_SMS[body.decision]}"
    result = await db.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status.in_(("completed", "decision_pending")))
        .values(
            human_decision=body.decision,
            human_decision_notes=body.notes,
            human_decision_at=datetime.now(UTC).replace(tzinfo=None),
            sms_body=message,
            status="finalized",
        )
        .returning(Claim.send_sms, Claim.customer_phone)
    )
    notification = result.one_or_none()
    if notification is None:
        await db.refresh(claim)
        if _is_replay(claim, body):
            return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
        raise HTTPException(status_code=409, detail="Claim must be in 'completed' status to decide")

    db.add(ClaimEvent(
        claim_id=claim_id,
        event_type="decision_recorded",
        actor=body.reviewer,
        payload={
            "decision": body.decision,
            "notes": body.notes,
            "recommendation": claim.final_recommendation,
            "overall_risk_level": claim.overall_risk_level,
        },
    ))
    await db.commit()

    if notification.send_sms and notification.customer_phone:
        background_tasks.add_task(notify_customer, notification.customer_phone, message)

    return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
