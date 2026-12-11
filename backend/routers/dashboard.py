from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.database import get_db
from backend.db.models import Claim
from backend.schemas.claim import ClaimListSummary, DecisionCreate
from backend.services.sms_service import notify_customer

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])

DECISION_SMS = {
    "APPROVE": "Your claim has been approved.",
    "REJECT": "Your claim has been rejected. Please contact your insurer for details.",
    "CONDITIONAL": "Your claim has been approved subject to conditions. Please contact your insurer for details.",
}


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
        existing = await db.get(Claim, claim_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Claim not found")
        if existing.status == "finalized" and existing.human_decision == body.decision and existing.human_decision_notes == body.notes:
            return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
        raise HTTPException(status_code=409, detail="Claim must be in 'completed' status to decide")

    await db.commit()

    if notification.send_sms and notification.customer_phone:
        background_tasks.add_task(notify_customer, notification.customer_phone, message)

    return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
