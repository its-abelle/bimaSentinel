"""BimaSentinel FastAPI backend — bridges frontend to LangGraph agent."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.db.database import init_db
from backend.routers import claims, customers, dashboard, documents, investigation
from backend.services.agent_service import mark_interrupted_runs, stop_active_runs


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    await init_db()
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.UPLOAD_DIR.exists():
    app.mount("/uploads", StaticFiles(directory=str(settings.UPLOAD_DIR)), name="uploads")

app.include_router(claims.router)
app.include_router(investigation.router)
app.include_router(documents.router)
app.include_router(customers.router)
app.include_router(dashboard.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
