from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from backend.config import settings

engine = create_async_engine(settings.DATABASE_URL, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db():
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    async with engine.begin() as conn:
        # Adds missing tables, such as claim_events, to older databases.
        await conn.run_sync(Base.metadata.create_all)
        columns = await conn.run_sync(lambda sync_conn: inspect(sync_conn).get_columns("claims"))
        column_names = {column["name"] for column in columns}
        if "document_id_number" not in column_names:
            await conn.exec_driver_sql("ALTER TABLE claims ADD COLUMN document_id_number VARCHAR(50) DEFAULT ''")
        if "investigation_id" not in column_names:
            await conn.exec_driver_sql("ALTER TABLE claims ADD COLUMN investigation_id VARCHAR(36)")
        if "human_decision_by" not in column_names:
            await conn.exec_driver_sql("ALTER TABLE claims ADD COLUMN human_decision_by VARCHAR(100)")
        officer_columns = await conn.run_sync(lambda sync_conn: inspect(sync_conn).get_columns("officers"))
        if "disabled" not in {column["name"] for column in officer_columns}:
            await conn.exec_driver_sql("ALTER TABLE officers ADD COLUMN disabled BOOLEAN NOT NULL DEFAULT 0")
