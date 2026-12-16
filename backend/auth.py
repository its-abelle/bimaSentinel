"""Officer sign-in: scrypt password hashes and server-side sessions behind an HttpOnly cookie."""

import asyncio
import hashlib
import hmac
import logging
import math
import secrets
import time
import weakref
from collections import deque
from datetime import UTC, datetime, timedelta

from fastapi import Depends, HTTPException, Request
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.config import configured_officers, demo_accounts_enabled, settings
from backend.db.database import get_db
from backend.db.models import Officer, OfficerSession

logger = logging.getLogger(__name__)

# scrypt cost parameters (about 16 MiB and tens of milliseconds per hash).
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2**14, 8, 1, 32


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(digest)
        candidate = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, expected)


# Checked when the username is unknown, so a miss takes as long as a wrong password.
_UNKNOWN_USER_HASH = hash_password(secrets.token_hex(16))

# Login limits, kept in memory per API process (run one process for the demo).
LOGIN_WINDOW_SECONDS = 15 * 60
MAX_FAILURES_PER_USERNAME = 5
MAX_FAILURES_PER_ADDRESS = 20
# scrypt uses about 16 MiB and tens of milliseconds; cap how many run at once.
MAX_CONCURRENT_HASHES = 2
HASH_QUEUE_SECONDS = 5.0


class LoginBusy(RuntimeError):
    """Too many password checks are already running."""


class LoginThrottle:
    """Failed sign-ins per key in a sliding window."""

    MAX_KEYS = 10_000

    def __init__(self):
        self._failures: dict[str, deque[float]] = {}

    def _recent(self, key: str, now: float) -> deque[float]:
        attempts = self._failures.get(key, deque())
        while attempts and attempts[0] <= now - LOGIN_WINDOW_SECONDS:
            attempts.popleft()
        return attempts

    def retry_after(self, key: str, limit: int) -> int:
        """Seconds until `key` may try again; 0 if it may try now."""
        now = time.monotonic()
        attempts = self._recent(key, now)
        if len(attempts) < limit:
            return 0
        return max(1, math.ceil(attempts[len(attempts) - limit] + LOGIN_WINDOW_SECONDS - now))

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        if len(self._failures) >= self.MAX_KEYS:
            # Drop keys with no recent failures before growing further.
            self._failures = {name: kept for name, value in self._failures.items() if (kept := self._recent(name, now))}
        attempts = self._recent(key, now)
        attempts.append(now)
        self._failures[key] = attempts

    def clear(self, key: str) -> None:
        self._failures.pop(key, None)

    def reset(self) -> None:
        self._failures.clear()


login_throttle = LoginThrottle()
_hash_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _hash_slot() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slot = _hash_slots.get(loop)
    if slot is None:
        slot = _hash_slots[loop] = asyncio.Semaphore(MAX_CONCURRENT_HASHES)
    return slot


async def _verify_limited(password: str, stored: str) -> bool:
    """verify_password off the event loop, with at most MAX_CONCURRENT_HASHES at once."""
    slot = _hash_slot()
    try:
        await asyncio.wait_for(slot.acquire(), timeout=HASH_QUEUE_SECONDS)
    except TimeoutError:
        raise LoginBusy("Sign-in is busy. Try again shortly.") from None
    try:
        return await asyncio.to_thread(verify_password, password, stored)
    finally:
        slot.release()


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def authenticate(db: AsyncSession, username: str, password: str) -> Officer | None:
    officer = await db.scalar(select(Officer).where(Officer.username == username.strip()))
    if officer is not None and officer.disabled:
        officer = None
    # scrypt is deliberately slow; keep it off the event loop and bound how many run together.
    matched = await _verify_limited(password, officer.password_hash if officer else _UNKNOWN_USER_HASH)
    return officer if officer is not None and matched else None


async def create_session(db: AsyncSession, officer: Officer) -> str:
    token = secrets.token_urlsafe(32)
    now = _now()
    await db.execute(delete(OfficerSession).where(OfficerSession.expires_at <= now))
    db.add(OfficerSession(
        token_hash=_token_hash(token),
        officer_id=officer.id,
        created_at=now,
        expires_at=now + timedelta(minutes=settings.SESSION_TTL_MINUTES),
    ))
    await db.commit()
    return token


async def end_session(db: AsyncSession, token: str) -> None:
    await db.execute(delete(OfficerSession).where(OfficerSession.token_hash == _token_hash(token)))
    await db.commit()


async def officer_for_token(db: AsyncSession, token: str | None) -> Officer | None:
    """The officer behind a live session token: unexpired, and the officer still exists and is enabled."""
    if not token:
        return None
    session = await db.get(OfficerSession, _token_hash(token), populate_existing=True)
    if session is None or session.expires_at <= _now():
        return None
    officer = session.officer
    if officer is None or officer.disabled:
        return None
    return officer


async def current_officer(request: Request, db: AsyncSession = Depends(get_db)) -> Officer:
    """Return the signed-in officer, or reject the request with 401."""
    officer = await officer_for_token(db, request.cookies.get(settings.SESSION_COOKIE_NAME))
    if officer is None:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    return officer


async def seed_officers(sessions: async_sessionmaker) -> None:
    """Make the database's officers match the configuration.

    Configured officers are created or re-enabled, and a changed password ends their sessions.
    Every other officer, such as a demo account from an earlier local run or a removed or renamed
    officer, is disabled and their sessions are revoked.
    """
    if settings.DEMO_ACCOUNTS and not demo_accounts_enabled():
        logger.warning("BIMA_DEMO_ACCOUNTS is ignored unless BIMA_ENV=local; no demo officers were created.")
    officers = configured_officers()
    if not officers:
        logger.warning("No officers are configured. Set BIMA_OFFICER_USERNAME and BIMA_OFFICER_PASSWORD.")
    configured = {entry["username"] for entry in officers}
    async with sessions() as db:
        for entry in officers:
            officer = await db.scalar(select(Officer).where(Officer.username == entry["username"]))
            if officer is None:
                db.add(Officer(
                    username=entry["username"],
                    display_name=entry["display_name"],
                    role=entry["role"],
                    password_hash=await asyncio.to_thread(hash_password, entry["password"]),
                ))
                continue
            changed = officer.disabled or officer.role != entry["role"]
            if not await asyncio.to_thread(verify_password, entry["password"], officer.password_hash):
                officer.password_hash = await asyncio.to_thread(hash_password, entry["password"])
                changed = True
            if changed:
                await db.execute(delete(OfficerSession).where(OfficerSession.officer_id == officer.id))
            officer.display_name, officer.role, officer.disabled = entry["display_name"], entry["role"], False
        stale = (await db.scalars(select(Officer).where(Officer.username.not_in(configured)))).all()
        for officer in stale:
            if not officer.disabled:
                logger.warning("Disabling officer %s: not in the current configuration.", officer.username)
            officer.disabled = True
        if stale:
            await db.execute(delete(OfficerSession).where(OfficerSession.officer_id.in_([o.id for o in stale])))
        await db.commit()
