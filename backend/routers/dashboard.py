from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.database import get_db
from backend.db.models import Claim
from backend.schemas.claim import ClaimListSummary, DecisionCreate

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/claims", response_model=list[ClaimListSummary])
async def dashboard_claims(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Claim).order_by(Claim.created_at.desc()))
    return result.scalars().all()


@router.post("/claims/{claim_id}/decision")
async def make_decision(
    claim_id: str,
    body: DecisionCreate,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Claim).where(Claim.id == claim_id))
    claim = result.scalar_one_or_none()
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")
    if claim.status != "completed":
        raise HTTPException(status_code=409, detail="Claim must be in 'completed' status to decide")

    claim.human_decision = body.decision
    claim.human_decision_notes = body.notes
    claim.human_decision_at = datetime.utcnow()
    claim.status = "finalized"
    await db.commit()

    # Dispatch SMS after human decision
    if claim.send_sms and claim.sms_body and claim.customer_phone:
        from backend.services.sms_service import dispatch_sms
        await dispatch_sms(phone=claim.customer_phone, message=claim.sms_body)

    return {"claim_id": claim_id, "status": "finalized", "decision": body.decision}
