import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import current_officer
from backend.config import settings
from backend.db.database import get_db
from backend.db.models import Claim, Document

router = APIRouter(prefix="/api", tags=["documents"], dependencies=[Depends(current_officer)])

UPLOAD_DIR = settings.UPLOAD_DIR


@router.post("/claims/{claim_id}/documents")
async def upload_document(
    claim_id: str,
    file: UploadFile = File(...),
    doc_type: str = "",
    form_doc_type: Annotated[str, Form(alias="doc_type")] = "",
    db: AsyncSession = Depends(get_db),
):
    filename = file.filename or ""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"File type .{ext} not allowed")

    contents = await file.read(settings.MAX_UPLOAD_SIZE + 1)
    if len(contents) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit")
    if not contents:
        raise HTTPException(status_code=400, detail="File is empty")

    # Serialize changes to evidence with the investigation's input snapshot.
    updated = await db.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status.in_(("pending", "failed", "stopped")))
        .values(status=Claim.status)
        .returning(Claim.id)
    )
    if updated.scalar_one_or_none() is None:
        if await db.get(Claim, claim_id) is None:
            raise HTTPException(status_code=404, detail="Claim not found")
        raise HTTPException(status_code=409, detail="Attachments can be added before an investigation or after a failed run")

    doc_id = str(uuid.uuid4())
    stored_name = f"{doc_id}.{ext}"
    claim_dir = UPLOAD_DIR / claim_id
    claim_dir.mkdir(parents=True, exist_ok=True)
    stored_path = claim_dir / stored_name
    stored_path.write_bytes(contents)

    document = Document(
        id=doc_id,
        claim_id=claim_id,
        doc_type=form_doc_type or doc_type,
        filename=filename,
        stored_path=str(stored_path),
    )
    db.add(document)
    try:
        await db.commit()
    except Exception:
        stored_path.unlink(missing_ok=True)
        raise

    return {
        "id": document.id,
        "claim_id": document.claim_id,
        "filename": document.filename,
        "doc_type": document.doc_type,
    }


@router.get("/claims/{claim_id}/documents")
async def list_documents(claim_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Document).where(Document.claim_id == claim_id).order_by(Document.uploaded_at.desc())
    )
    docs = result.scalars().all()
    return [
        {
            "id": d.id,
            "claim_id": d.claim_id,
            "filename": d.filename,
            "doc_type": d.doc_type,
            "uploaded_at": d.uploaded_at.isoformat() if d.uploaded_at else "",
        }
        for d in docs
    ]


@router.get("/documents/{doc_id}")
async def download_document(doc_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == doc_id))
    doc = result.scalar_one_or_none()
    if not doc or not Path(doc.stored_path).is_file():
        raise HTTPException(status_code=404, detail="Document not found")
    return FileResponse(doc.stored_path, filename=doc.filename, headers={"Cache-Control": "private, no-store"})
