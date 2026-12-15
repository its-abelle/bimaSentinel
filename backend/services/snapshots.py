"""The saved investigation result (`investigation_completed` event) that a decision is made on."""

from sqlalchemy import and_, exists, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.models import Claim, ClaimEvent

DECIDABLE_STATUSES = ("completed", "decision_pending")


def _snapshot_of_current_run():
    """SQL: the claim has an investigation_completed event for its current investigation_id."""
    return exists().where(
        ClaimEvent.claim_id == Claim.id,
        ClaimEvent.event_type == "investigation_completed",
        ClaimEvent.payload["investigation_id"].as_string() == Claim.investigation_id,
    )


def needs_rerun_clause():
    """SQL: a decidable claim without a saved result for its current run.

    Claims completed before investigation ids existed have a null id; others have a completion
    event that lacks the id. Neither can be decided, so they may be investigated again.
    """
    return and_(
        Claim.status.in_(DECIDABLE_STATUSES),
        or_(Claim.investigation_id.is_(None), ~_snapshot_of_current_run()),
    )


async def snapshot_event_id(db: AsyncSession, claim_id: str, investigation_id: str | None) -> int | None:
    """The id of the investigation_completed event saved for this run, if there is one."""
    if not investigation_id:
        return None
    return await db.scalar(
        select(ClaimEvent.id)
        .where(
            ClaimEvent.claim_id == claim_id,
            ClaimEvent.event_type == "investigation_completed",
            ClaimEvent.payload["investigation_id"].as_string() == investigation_id,
        )
        .order_by(ClaimEvent.id.desc())
        .limit(1)
    )


async def needs_rerun(db: AsyncSession, claim_id: str) -> bool:
    return bool(await db.scalar(select(Claim.id).where(Claim.id == claim_id, needs_rerun_clause())))
