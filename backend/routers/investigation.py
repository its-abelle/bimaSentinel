from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import current_officer, officer_for_token
from backend.config import settings
from backend.db.database import async_session, get_db
from backend.db.models import Claim, ClaimEvent, Document, Officer
from backend.services.snapshots import needs_rerun_clause
from graph.document.tools import document_type_label
from backend.services.agent_service import (
    active_runs,
    cancel_investigation,
    finish_investigation,
    launch_investigation,
    register_investigation,
    stream_claim_status,
)

router = APIRouter(prefix="/api/claims", tags=["investigation"], dependencies=[Depends(current_officer)])



@router.post("/{claim_id}/investigate")
async def start_investigation(claim_id: str, db: AsyncSession = Depends(get_db),
                              officer: Officer = Depends(current_officer)):
    investigation_id = str(uuid4())
    actor = officer.username
    # Read before the update: a decidable claim may run again only when it has no saved result to decide on.
    legacy = await db.scalar(select(Claim.status).where(Claim.id == claim_id, needs_rerun_clause()))
    updated = await db.execute(
        update(Claim)
        .where(Claim.id == claim_id, or_(Claim.status.in_(("pending", "failed", "stopped")), needs_rerun_clause()))
        .values(status="investigating", investigation_id=investigation_id)
        .returning(Claim)
    )
    claim = updated.scalar_one_or_none()
    if claim is not None and legacy:
        db.add(ClaimEvent(claim_id=claim_id, event_type="investigation_rerun", actor=actor, payload={
            "reason": "The claim had no saved investigation result to decide on.",
            "previous_status": legacy,
            "investigation_id": investigation_id,
        }))
    if claim is None:
        status = await db.scalar(select(Claim.status).where(Claim.id == claim_id))
        if status is None:
            raise HTTPException(status_code=404, detail="Claim not found")
        if status in ("investigating", "completed"):
            return {"claim_id": claim_id, "status": status}
        raise HTTPException(status_code=409, detail=f"Claim status is {status}; cannot start investigation")

    # Load uploaded document paths
    doc_result = await db.execute(
        select(Document).where(Document.claim_id == claim_id)
    )
    docs = doc_result.scalars().all()
    submitted = [
        {"doc_type": document_type_label(item)} if isinstance(item, str) else item
        for item in (claim.documents_submitted or [])
        if isinstance(item, (str, dict))
    ]
    reported_types = {item.get("doc_type") for item in submitted if isinstance(item.get("doc_type"), str)}
    for kind in dict.fromkeys(document.doc_type for document in docs if document.doc_type):
        name = document_type_label(kind)
        if name not in reported_types:
            submitted.append({"doc_type": name})
            reported_types.add(name)

    claim_dict = {
        "id": claim.id,
        "investigation_id": investigation_id,
        "vehicle_registration": claim.vehicle_registration,
        "customer_id": claim.customer_id,
        "policy_number": claim.policy_number,
        "documents_submitted": submitted,
        "received_document_types": [document_type_label(document.doc_type) for document in docs],
        "police_report_number": claim.police_report_number or "",
        "incident_date": claim.incident_date or "",
        "damage_description": claim.damage_description or "",
        "claim_amount": claim.claim_amount or 0.0,
        "customer_name": claim.customer_name or "",
        "customer_email": claim.customer_email or "",
        "customer_phone": claim.customer_phone or "",
        # Images and PDFs; the investigation may read only these registered paths.
        "uploaded_document_paths": [document.stored_path for document in docs],
        "uploaded_document_types": [document.doc_type for document in docs],
        "uploaded_document_ids": [document.id for document in docs],
    }
    run = register_investigation(claim_id, investigation_id)
    try:
        await db.commit()
    except BaseException:
        finish_investigation(claim_id, run)
        raise
    launch_investigation(claim_dict, run)
    return {"claim_id": claim_id, "status": "investigating"}


@router.post("/{claim_id}/investigate/stop")
async def stop_investigation(claim_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status == "investigating")
        .values(status="stopped")
        .returning(Claim.investigation_id)
    )
    updated = result.one_or_none()
    if updated is None:
        status = await db.scalar(select(Claim.status).where(Claim.id == claim_id))
        if status is None:
            raise HTTPException(status_code=404, detail="Claim not found")
        if status != "stopped":
            raise HTTPException(status_code=409, detail="This claim has no running investigation")
    else:
        run = active_runs.get(claim_id)
        await db.commit()
        if run is not None and run.id == updated.investigation_id:
            cancel_investigation(claim_id, run)
    return {"claim_id": claim_id, "status": "stopped"}


@router.get("/{claim_id}/stream")
async def stream_investigation(claim_id: str, request: Request):
    async with async_session() as session:
        result = await session.execute(select(Claim.status, Claim.investigation_id).where(Claim.id == claim_id))
        claim = result.one_or_none()
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    token = request.cookies.get(settings.SESSION_COOKIE_NAME)

    async def still_signed_in() -> bool:
        # The stream outlives this request's dependencies; check the session in a fresh transaction.
        async with async_session() as session:
            return await officer_for_token(session, token) is not None

    return StreamingResponse(
        stream_claim_status(claim_id, claim.status, claim.investigation_id, still_signed_in),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
