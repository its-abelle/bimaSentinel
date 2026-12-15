from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import current_officer
from backend.db.database import get_db
from backend.db.models import Claim, ClaimEvent
from backend.schemas.claim import ClaimCreate, ClaimEventResponse, ClaimResponse
from backend.services.sms_service import notify_customer
from backend.services.snapshots import needs_rerun

router = APIRouter(prefix="/api/claims", tags=["claims"], dependencies=[Depends(current_officer)])


@router.post("", response_model=ClaimResponse, status_code=201)
async def create_claim(body: ClaimCreate, background_tasks: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    claim = Claim(**body.model_dump())
    db.add(claim)
    await db.commit()
    await db.refresh(claim)

    if claim.customer_phone:
        background_tasks.add_task(
            notify_customer,
            claim.customer_phone,
            "BimaSentinel: We received your claim. We will update you once a decision has been made.",
        )

    return claim


@router.get("", response_model=list[ClaimResponse])
async def list_claims(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Claim).order_by(Claim.created_at.desc()))
    return result.scalars().all()


@router.get("/{claim_id}", response_model=ClaimResponse)
async def get_claim(claim_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Claim).where(Claim.id == claim_id))
    claim = result.scalar_one_or_none()
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")
    response = ClaimResponse.model_validate(claim)
    response.needs_rerun = await needs_rerun(db, claim_id)
    return response


@router.get("/{claim_id}/events", response_model=list[ClaimEventResponse])
async def list_claim_events(claim_id: str, db: AsyncSession = Depends(get_db)):
    if await db.get(Claim, claim_id) is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    result = await db.execute(
        select(ClaimEvent).where(ClaimEvent.claim_id == claim_id).order_by(ClaimEvent.created_at, ClaimEvent.id)
    )
    return result.scalars().all()
