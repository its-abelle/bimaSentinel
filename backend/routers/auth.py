from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import authenticate, create_session, current_officer, end_session
from backend.config import settings
from backend.db.database import get_db
from backend.db.models import Officer
from backend.schemas.auth import LoginRequest, OfficerResponse

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=OfficerResponse)
async def login(body: LoginRequest, response: Response, db: AsyncSession = Depends(get_db)):
    officer = await authenticate(db, body.username, body.password)
    if officer is None:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = await create_session(db, officer)
    response.set_cookie(
        settings.SESSION_COOKIE_NAME,
        token,
        max_age=settings.SESSION_TTL_MINUTES * 60,
        httponly=True,
        samesite="strict",
        secure=settings.SESSION_COOKIE_SECURE,
        path="/",
    )
    return officer


@router.post("/logout", status_code=204)
async def logout(request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    if token := request.cookies.get(settings.SESSION_COOKIE_NAME):
        await end_session(db, token)
    response.delete_cookie(
        settings.SESSION_COOKIE_NAME, path="/", httponly=True, samesite="strict", secure=settings.SESSION_COOKIE_SECURE,
    )
    response.status_code = 204
    return response


@router.get("/me", response_model=OfficerResponse)
async def me(officer: Officer = Depends(current_officer)):
    return officer
