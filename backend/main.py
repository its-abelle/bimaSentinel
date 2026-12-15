"""BimaSentinel FastAPI backend — bridges frontend to LangGraph agent."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.auth import seed_officers
from backend.config import settings
from backend.csrf import OriginCheckMiddleware
from backend.db.database import async_session, init_db
from backend.routers import auth, claims, customers, dashboard, documents, investigation
from backend.services.agent_service import mark_interrupted_runs, stop_active_runs


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    await init_db()
    await seed_officers(async_session)
    await mark_interrupted_runs()
    try:
        yield
    finally:
        await stop_active_runs()


app = FastAPI(
    title="BimaSentinel API",
    version="0.1.0",
    lifespan=lifespan,
)

# Added first, so it runs inside CORS: preflight requests are answered by CORS, unsafe methods are checked here.
app.add_middleware(OriginCheckMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Attachments are served only through the authenticated /api/documents/{id} route.
app.include_router(auth.router)
app.include_router(claims.router)
app.include_router(investigation.router)
app.include_router(documents.router)
app.include_router(customers.router)
app.include_router(dashboard.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
