from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.database import get_db
from backend.db.models import Claim
from backend.schemas.claim import ClaimCreate, ClaimResponse

router = APIRouter(prefix="/api/claims", tags=["claims"])


@router.post("", response_model=ClaimResponse, status_code=201)
async def create_claim(body: ClaimCreate, db: AsyncSession = Depends(get_db)):
    claim = Claim(**body.model_dump())
    db.add(claim)
    await db.commit()
    await db.refresh(claim)

    # Dispatch SMS — claim submission notification
    if claim.customer_phone:
        from backend.services.sms_service import dispatch_sms
        await dispatch_sms(
            phone=claim.customer_phone,
            message="BimaSentinel: Thank you for submitting your claim. It is now under review. We will update you once a decision has been made.",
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
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Claim not found")
    return claim
