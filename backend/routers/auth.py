from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import (
    MAX_FAILURES_PER_ADDRESS,
    MAX_FAILURES_PER_USERNAME,
    LoginBusy,
    authenticate,
    create_session,
    current_officer,
    end_session,
    login_throttle,
)
from backend.config import settings
from backend.db.database import get_db
from backend.db.models import Officer
from backend.schemas.auth import LoginRequest, OfficerResponse

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=OfficerResponse)
async def login(body: LoginRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    user_key = f"user:{body.username.strip().casefold()}"
    address_key = f"address:{request.client.host if request.client else 'unknown'}"
    wait = max(login_throttle.retry_after(user_key, MAX_FAILURES_PER_USERNAME),
               login_throttle.retry_after(address_key, MAX_FAILURES_PER_ADDRESS))
    if wait:
        raise HTTPException(status_code=429, detail="Too many failed sign-in attempts. Try again later.",
                            headers={"Retry-After": str(wait)})
    try:
        officer = await authenticate(db, body.username, body.password)
    except LoginBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "1"}) from None
    if officer is None:
        login_throttle.record_failure(user_key)
        login_throttle.record_failure(address_key)
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    # A correct password clears the username's count; the address keeps its failures.
    login_throttle.clear(user_key)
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
