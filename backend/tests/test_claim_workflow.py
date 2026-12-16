import asyncio
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend import auth as auth_module
from backend.auth import login_throttle, seed_officers
from backend.config import DEMO_OFFICERS, settings
from backend.db import database as database_module
from backend.db.database import Base
from backend.db.models import Claim, ClaimEvent
from backend.main import app
from backend.routers import documents, investigation
from backend.services import agent_service, sms_service
from graph.investigation_limits import reserve_model_attempt


INVESTIGATION_ID = "synthetic-investigation"


class ControlledGraph:
    def __init__(self):
        self.calls = []
        self.release = asyncio.Event()
        self.fail = False
        self.reserve_before_finish = False

    async def astream_events(self, state, **options):
        self.calls.append(state)
        yield {"event": "on_chain_start", "name": "LangGraph", "run_id": "root", "parent_ids": []}
        await self.release.wait()
        if self.reserve_before_finish:
            reserve_model_attempt()
            reserve_model_attempt()
        if self.fail:
            raise RuntimeError("Synthetic investigation error")
        yield {
            "event": "on_chain_end",
            "name": "LangGraph",
            "run_id": "root",
            "parent_ids": [],
            "data": {"output": {
                "overall_risk_level": "LOW",
                "overall_risk_score": 7,
                "final_recommendation": "AUTO_APPROVE",
                "send_sms": True,
                "sms_body": "Draft approval",
            }},
        }


class ClaimWorkflowTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        temporary_path = Path(temporary.name)
        engine = create_async_engine(f"sqlite+aiosqlite:///{temporary_path / 'claims.db'}")
        self.engine = engine
        self.addAsyncCleanup(engine.dispose)
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)
        self.graph = ControlledGraph()
        self.dispatch = AsyncMock(return_value={"success": True})

        async def database():
            async with self.sessions() as session:
                yield session

        override = patch.dict(app.dependency_overrides, {investigation.get_db: database})
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(override)
        patches.enter_context(patch.object(agent_service, "async_session", self.sessions))
        patches.enter_context(patch.object(agent_service, "compiled_main", self.graph))
        patches.enter_context(patch.object(investigation, "async_session", self.sessions))
        patches.enter_context(patch.object(documents, "UPLOAD_DIR", temporary_path / "uploads"))
        patches.enter_context(patch.object(sms_service, "dispatch_sms", self.dispatch))
        patches.enter_context(patch.object(settings, "AT_API_KEY", "synthetic-test"))
        self.addAsyncCleanup(agent_service.stop_active_runs)
        login_throttle.reset()
        self.addCleanup(login_throttle.reset)
        with self.demo_accounts():
            await seed_officers(self.sessions)
        self.client = await self.signed_in_client(DEMO_OFFICERS[0])

    @staticmethod
    def demo_accounts(enabled: bool = True, environment: str = "local") -> ExitStack:
        stack = ExitStack()
        stack.enter_context(patch.object(settings, "ENVIRONMENT", environment))
        stack.enter_context(patch.object(settings, "DEMO_ACCOUNTS", enabled))
        return stack

    @staticmethod
    def new_client() -> AsyncClient:
        # Session cookies are Secure by default, so the test client talks HTTPS.
        return AsyncClient(transport=ASGITransport(app=app), base_url="https://localhost")

    async def signed_in_client(self, officer: dict) -> AsyncClient:
        client = self.new_client()
        self.addAsyncCleanup(client.aclose)
        response = await client.post("/api/auth/login", json={"username": officer["username"], "password": officer["password"]})
        self.assertEqual(response.status_code, 200, response.text)
        return client

    async def claim_snapshot(self, claim_id: str) -> dict:
        return (await self.client.get(f"/api/claims/{claim_id}")).json()

    async def create_claim(self):
        created = await self.client.post("/api/claims", json={
            "vehicle_registration": "KAA 001A", "customer_id": "DEMO", "policy_number": "DEMO",
            "customer_phone": "0700000000",
        })
        self.assertEqual(created.status_code, 201, created.text)
        return created.json()["id"]

    async def test_two_starts_and_two_streams_share_one_investigation(self):
        claim_id = await self.create_claim()
        path = f"/api/claims/{claim_id}"
        idle = await self.client.get(f"{path}/stream")
        self.assertIn('"event": "error"', idle.text)
        self.assertEqual(self.graph.calls, [])

        attachment = await self.client.post(
            f"{path}/documents", data={"doc_type": "police_abstract"},
            files={"file": ("report.pdf", b"%PDF-Synthetic", "application/pdf")},
        )
        self.assertEqual(attachment.status_code, 200, attachment.text)
        self.assertEqual(attachment.json()["doc_type"], "police_abstract")

        starts = await asyncio.gather(*(self.client.post(f"{path}/investigate") for _ in range(2)))
        self.assertEqual([response.status_code for response in starts], [200, 200])
        late_upload = await self.client.post(
            f"{path}/documents", data={"doc_type": "other"}, files={"file": ("late.pdf", b"late")},
        )
        self.assertEqual(late_upload.status_code, 409, late_upload.text)

        subscribe = agent_service.InvestigationRun.subscribe
        subscribed = asyncio.Event()
        subscribers = 0

        async def track_subscription(run, still_authorized=None):
            nonlocal subscribers
            subscribers += 1
            if subscribers == 2:
                subscribed.set()
            async for event in subscribe(run, still_authorized):
                yield event

        with patch.object(agent_service.InvestigationRun, "subscribe", track_subscription):
            first_stream = asyncio.create_task(self.client.get(f"{path}/stream"))
            second_stream = asyncio.create_task(self.client.get(f"{path}/stream"))
            try:
                await asyncio.wait_for(subscribed.wait(), timeout=5)
            finally:
                self.graph.release.set()
                streams = await asyncio.gather(first_stream, second_stream)
        self.assertTrue(all('"event": "status"' in stream.text for stream in streams))
        self.assertTrue(all('"event": "complete"' in stream.text for stream in streams))
        self.assertEqual(len(self.graph.calls), 1)
        self.assertEqual(len(self.graph.calls[0]["uploaded_document_paths"]), 1)
        self.assertTrue(self.graph.calls[0]["uploaded_document_paths"][0].endswith(".pdf"))
        self.assertEqual(self.graph.calls[0]["uploaded_document_types"], ["police_abstract"])
        self.assertEqual(self.graph.calls[0]["documents_submitted"], [{"doc_type": "Police Abstract"}])
        self.assertEqual((await self.client.get(path)).json()["overall_risk_score"], 7)

        replay = await self.client.post(f"{path}/investigate")
        self.assertEqual(replay.json()["status"], "completed")
        self.assertEqual(len(self.graph.calls), 1)

        decision_path = f"/api/dashboard/claims/{claim_id}/decision"
        investigation_id = (await self.claim_snapshot(claim_id))["investigation_id"]
        decision = {"decision": "REJECT", "notes": "Reviewed the supporting evidence", "investigation_id": investigation_id}
        for _ in range(2):
            saved = await self.client.post(decision_path, json=decision)
            self.assertEqual(saved.status_code, 200, saved.text)
        conflict = await self.client.post(decision_path, json={"decision": "APPROVE", "investigation_id": investigation_id})
        self.assertEqual(conflict.status_code, 409)
        events = (await self.client.get(f"{path}/events")).json()
        self.assertEqual([event["event_type"] for event in events], ["investigation_completed", "decision_recorded"])
        completed, decided = events
        self.assertEqual(completed["actor"], "system")
        self.assertEqual(completed["payload"]["recommendation"], "AUTO_APPROVE")
        self.assertEqual(completed["payload"]["overall_risk_level"], "LOW")
        self.assertEqual(completed["payload"]["investigation_id"], investigation_id)
        self.assertEqual(completed["payload"]["evidence"], [])
        [attachment_ref] = completed["payload"]["attachments"]
        self.assertEqual(attachment_ref["document_id"], attachment.json()["id"])
        self.assertEqual(attachment_ref["doc_type"], "police_abstract")
        self.assertEqual(decided["actor"], DEMO_OFFICERS[0]["username"])
        self.assertEqual(decided["payload"]["decision"], "REJECT")
        self.assertEqual(decided["payload"]["investigation_id"], investigation_id)
        self.assertEqual(decided["payload"]["investigation_event_id"], completed["id"])
        self.assertEqual(decided["payload"]["recommendation"], "AUTO_APPROVE")
        self.assertEqual(self.dispatch.await_count, 2)
        self.assertIn("rejected", self.dispatch.await_args.args[1])
        self.assertEqual((await self.client.get(path)).json()["human_decision"], "REJECT")

    async def test_failed_and_interrupted_runs_can_be_retried(self):
        claim_id = await self.create_claim()
        path = f"/api/claims/{claim_id}"
        self.graph.fail = True
        with self.assertLogs(agent_service.logger, level="ERROR"):
            await self.client.post(f"{path}/investigate")
            task = agent_service.active_runs[claim_id].task
            self.graph.release.set()
            await task
        self.assertEqual((await self.client.get(path)).json()["status"], "failed")

        async with self.sessions() as session:
            claim = await session.get(Claim, claim_id)
            claim.status = "investigating"
            await session.commit()
        await agent_service.mark_interrupted_runs()
        self.assertEqual((await self.client.get(path)).json()["status"], "failed")

        self.graph.fail = False
        retry = await self.client.post(f"{path}/investigate")
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertIn('"event": "complete"', (await self.client.get(f"{path}/stream")).text)
        self.assertEqual(len(self.graph.calls), 2)

    async def test_stop_cancels_the_run_and_claim_can_be_retried(self):
        claim_id = await self.create_claim()
        path = f"/api/claims/{claim_id}"
        self.assertEqual((await self.client.post(f"{path}/investigate")).status_code, 200)
        first_run = agent_service.active_runs[claim_id]

        subscribe = first_run.subscribe
        subscribed = asyncio.Event()

        async def track_subscription(still_authorized=None):
            subscribed.set()
            async for event in subscribe(still_authorized):
                yield event

        with patch.object(first_run, "subscribe", track_subscription):
            stream = asyncio.create_task(self.client.get(f"{path}/stream"))
            try:
                await asyncio.wait_for(subscribed.wait(), timeout=5)
                for _ in range(2):
                    stopped = await self.client.post(f"{path}/investigate/stop")
                    self.assertEqual(stopped.status_code, 200, stopped.text)
                    self.assertEqual(stopped.json()["status"], "stopped")
                self.assertIn('"event": "stopped"', (await asyncio.wait_for(stream, timeout=5)).text)
            finally:
                stream.cancel()
                await asyncio.gather(stream, return_exceptions=True)

        self.assertTrue(first_run.budget.cancelled.is_set())
        self.assertEqual((await self.client.get(path)).json()["status"], "stopped")
        self.assertIn('"event": "stopped"', (await self.client.get(f"{path}/stream")).text)
        self.assertEqual((await self.client.post(f"{path}/investigate")).status_code, 200)
        self.assertNotEqual(agent_service.active_runs[claim_id].id, first_run.id)
        self.graph.release.set()
        self.assertIn('"event": "complete"', (await self.client.get(f"{path}/stream")).text)
        self.assertEqual((await self.client.post(f"{path}/investigate/stop")).status_code, 409)

    async def test_request_limit_stops_the_investigation(self):
        claim_id = await self.create_claim()
        path = f"/api/claims/{claim_id}"
        self.graph.reserve_before_finish = True
        with patch.dict("os.environ", {"BIMA_MAX_MODEL_ATTEMPTS": "1"}):
            await self.client.post(f"{path}/investigate")
            run = agent_service.active_runs[claim_id]
            self.graph.release.set()
            await run.task
        self.assertEqual(run.budget.attempts, 1)
        self.assertEqual((await self.client.get(path)).json()["status"], "stopped")
        self.assertTrue(any("model request limit" in event for event in run.events))

    async def completed_claim(self, recommendation: str, risk_level: str) -> str:
        claim_id = await self.create_claim()
        async with self.sessions() as session:
            claim = await session.get(Claim, claim_id)
            claim.status = "completed"
            claim.investigation_id = INVESTIGATION_ID
            claim.final_recommendation = recommendation
            claim.overall_risk_level = risk_level
            session.add(ClaimEvent(claim_id=claim_id, event_type="investigation_completed", actor="system", payload={
                "investigation_id": INVESTIGATION_ID, "recommendation": recommendation, "overall_risk_level": risk_level,
            }))
            await session.commit()
        return claim_id

    async def test_decisions_need_justified_notes(self):
        short = "Looks fine"
        justified = "Checked the abstract, P50 and repair quote."
        cases = [
            ("REJECT", "STANDARD_REVIEW", "LOW", short, 422),
            ("APPROVE", "MANUAL_REVIEW", "MEDIUM", short, 422),
            ("CONDITIONAL", "MANUAL_REVIEW", "HIGH", short, 422),
            ("APPROVE", "MANUAL_REVIEW", "UNKNOWN", "", 422),
            ("CONDITIONAL", "MANUAL_REVIEW", "CRITICAL", justified, 200),
            ("APPROVE", "STANDARD_REVIEW", "LOW", "", 200),
            # A conditional approval must state its conditions, whatever the risk.
            ("CONDITIONAL", "MANUAL_REVIEW", "MEDIUM", short, 422),
            ("CONDITIONAL", "STANDARD_REVIEW", "LOW", "", 422),
            ("CONDITIONAL", "STANDARD_REVIEW", "LOW", "Subject to an assessor's inspection of the bumper.", 200),
        ]
        for decision, recommendation, risk_level, notes, expected in cases:
            with self.subTest(decision=decision, recommendation=recommendation, risk_level=risk_level, notes=notes):
                claim_id = await self.create_claim_for(recommendation, risk_level)
                path = f"/api/dashboard/claims/{claim_id}/decision"
                response = await self.client.post(path, json={
                    "decision": decision, "notes": notes, "investigation_id": INVESTIGATION_ID,
                })
                self.assertEqual(response.status_code, expected, response.text)
                events = (await self.client.get(f"/api/claims/{claim_id}/events")).json()
                decisions = [event for event in events if event["event_type"] == "decision_recorded"]
                self.assertEqual(len(decisions), 1 if expected == 200 else 0)
                status = (await self.client.get(f"/api/claims/{claim_id}")).json()["status"]
                self.assertEqual(status, "finalized" if expected == 200 else "completed")

        claim_id = await self.create_claim_for("STANDARD_REVIEW", "LOW")
        path = f"/api/dashboard/claims/{claim_id}/decision"
        # The reviewer comes from the session; a client-supplied reviewer is rejected.
        spoofed = await self.client.post(path, json={
            "decision": "APPROVE", "reviewer": "Someone Else", "investigation_id": INVESTIGATION_ID,
        })
        self.assertEqual(spoofed.status_code, 422)
        unbound = await self.client.post(path, json={"decision": "APPROVE"})
        self.assertEqual(unbound.status_code, 422)
        self.assertEqual((await self.client.get("/api/claims/missing/events")).status_code, 404)

    async def test_decision_is_bound_to_the_reviewed_investigation_and_officer(self):
        claim_id = await self.create_claim_for("STANDARD_REVIEW", "LOW")
        path = f"/api/dashboard/claims/{claim_id}/decision"
        stale = await self.client.post(path, json={"decision": "APPROVE", "investigation_id": "an-older-run"})
        self.assertEqual(stale.status_code, 409, stale.text)

        decision = {"decision": "APPROVE", "notes": "", "investigation_id": INVESTIGATION_ID}
        self.assertEqual((await self.client.post(path, json=decision)).status_code, 200)
        second_officer = await self.signed_in_client(DEMO_OFFICERS[1])
        replay = await second_officer.post(path, json=decision)
        self.assertEqual(replay.status_code, 409, replay.text)
        self.assertEqual((await self.client.post(path, json=decision)).status_code, 200)
        different_notes = await self.client.post(path, json={**decision, "notes": "A later note on the same claim."})
        self.assertEqual(different_notes.status_code, 409)

        events = (await self.client.get(f"/api/claims/{claim_id}/events")).json()
        self.assertEqual([event["actor"] for event in events], ["system", DEMO_OFFICERS[0]["username"]])
        self.assertEqual(events[1]["payload"]["officer"]["display_name"], DEMO_OFFICERS[0]["display_name"])
        self.assertEqual(events[1]["payload"]["investigation_event_id"], events[0]["id"])
        claim = await self.claim_snapshot(claim_id)
        self.assertEqual(claim["human_decision_by"], DEMO_OFFICERS[0]["username"])

        # A claim re-investigated after the officer loaded it cannot be decided on the old snapshot.
        claim_id = await self.create_claim_for("MANUAL_REVIEW", "HIGH")
        async with self.sessions() as session:
            row = await session.get(Claim, claim_id)
            row.status = "investigating"
            await session.commit()
        busy = await self.client.post(f"/api/dashboard/claims/{claim_id}/decision", json={
            "decision": "REJECT", "notes": "Rejected after reviewing the evidence.", "investigation_id": INVESTIGATION_ID,
        })
        self.assertEqual(busy.status_code, 409)

    async def decide_concurrently(self, claim_id: str, requests: list[tuple[AsyncClient, dict]]) -> list:
        """Send decisions that all read the claim before any of them updates it."""
        gate = asyncio.Barrier(len(requests))

        class GatedSession(AsyncSession):
            async def get(self, entity, *args, **kwargs):
                found = await super().get(entity, *args, **kwargs)
                if entity is Claim:
                    await gate.wait()
                return found

        gated = async_sessionmaker(self.engine, class_=GatedSession, expire_on_commit=False)

        async def database():
            async with gated() as session:
                yield session

        path = f"/api/dashboard/claims/{claim_id}/decision"
        with patch.dict(app.dependency_overrides, {investigation.get_db: database}):
            return await asyncio.wait_for(
                asyncio.gather(*(client.post(path, json=body) for client, body in requests)), timeout=30,
            )

    async def test_interleaved_decisions_never_fail_with_a_server_error(self):
        decision = {"decision": "APPROVE", "notes": "", "investigation_id": INVESTIGATION_ID}
        # The same officer submits twice (a double click): one decision, one replay.
        claim_id = await self.create_claim_for("STANDARD_REVIEW", "LOW")
        responses = await self.decide_concurrently(claim_id, [(self.client, decision), (self.client, decision)])
        self.assertEqual([response.status_code for response in responses], [200, 200], [r.text for r in responses])
        events = (await self.client.get(f"/api/claims/{claim_id}/events")).json()
        self.assertEqual([event["event_type"] for event in events].count("decision_recorded"), 1)

        # Two officers race: one wins, the other is told the claim changed.
        claim_id = await self.create_claim_for("STANDARD_REVIEW", "LOW")
        admin = await self.signed_in_client(DEMO_OFFICERS[1])
        responses = await self.decide_concurrently(claim_id, [(self.client, decision), (admin, decision)])
        self.assertEqual(sorted(response.status_code for response in responses), [200, 409], [r.text for r in responses])
        winner = DEMO_OFFICERS[[r.status_code for r in responses].index(200)]["username"]
        self.assertEqual((await self.claim_snapshot(claim_id))["human_decision_by"], winner)
        events = (await self.client.get(f"/api/claims/{claim_id}/events")).json()
        self.assertEqual([event["actor"] for event in events if event["event_type"] == "decision_recorded"], [winner])

    async def test_claims_without_a_saved_result_are_rerun_not_decided(self):
        decision = {"decision": "REJECT", "notes": "Rejected after reviewing the evidence.",
                    "investigation_id": INVESTIGATION_ID}
        # A completed claim whose completion event predates investigation ids.
        orphaned = await self.create_claim_for("MANUAL_REVIEW", "HIGH")
        # A claim completed before investigation ids existed at all.
        legacy = await self.create_claim_for("MANUAL_REVIEW", "HIGH")
        async with self.sessions() as session:
            await session.execute(text("UPDATE claim_events SET payload = '{}' WHERE claim_id = :id"), {"id": orphaned})
            await session.execute(text("UPDATE claims SET investigation_id = NULL, status = 'decision_pending' "
                                       "WHERE id = :id"), {"id": legacy})
            await session.commit()
        current = await self.create_claim_for("MANUAL_REVIEW", "HIGH")

        orphan_decision = await self.client.post(f"/api/dashboard/claims/{orphaned}/decision", json=decision)
        self.assertEqual(orphan_decision.status_code, 409, orphan_decision.text)
        self.assertIn("Re-run the investigation", orphan_decision.text)
        self.assertEqual((await self.client.post(f"/api/dashboard/claims/{legacy}/decision", json=decision)).status_code, 409)
        self.assertEqual([(await self.claim_snapshot(claim_id))["needs_rerun"] for claim_id in (orphaned, legacy, current)],
                         [True, True, False])

        # A claim with a saved result is not re-investigated.
        self.assertEqual((await self.client.post(f"/api/claims/{current}/investigate")).json()["status"], "completed")
        self.assertEqual(self.graph.calls, [])

        for claim_id in (orphaned, legacy):
            with self.subTest(claim_id=claim_id):
                started = await self.client.post(f"/api/claims/{claim_id}/investigate")
                self.assertEqual(started.json()["status"], "investigating", started.text)
                run = agent_service.active_runs[claim_id]
                self.graph.release.set()
                await run.task
                claim = await self.claim_snapshot(claim_id)
                self.assertEqual((claim["status"], claim["needs_rerun"]), ("completed", False))
                events = (await self.client.get(f"/api/claims/{claim_id}/events")).json()
                rerun = next(event for event in events if event["event_type"] == "investigation_rerun")
                self.assertEqual((rerun["actor"], rerun["payload"]["investigation_id"]),
                                 (DEMO_OFFICERS[0]["username"], claim["investigation_id"]))
                decided = await self.client.post(f"/api/dashboard/claims/{claim_id}/decision", json={
                    **decision, "investigation_id": claim["investigation_id"], "decision": "APPROVE",
                })
                self.assertEqual(decided.status_code, 200, decided.text)

    async def test_every_claim_route_requires_a_session(self):
        claim_id = await self.create_claim_for("STANDARD_REVIEW", "LOW")
        anonymous = self.new_client()
        self.addAsyncCleanup(anonymous.aclose)
        routes = [
            ("GET", "/api/claims"), ("POST", "/api/claims"), ("GET", f"/api/claims/{claim_id}"),
            ("GET", f"/api/claims/{claim_id}/events"), ("GET", f"/api/claims/{claim_id}/stream"),
            ("POST", f"/api/claims/{claim_id}/investigate"), ("POST", f"/api/claims/{claim_id}/investigate/stop"),
            ("GET", f"/api/claims/{claim_id}/documents"), ("POST", f"/api/claims/{claim_id}/documents"),
            ("GET", "/api/documents/any"), ("GET", "/api/dashboard/claims"),
            ("POST", f"/api/dashboard/claims/{claim_id}/decision"), ("GET", "/api/customers/CUS-001"),
            ("GET", "/api/auth/me"),
        ]
        for method, url in routes:
            with self.subTest(method=method, url=url):
                self.assertEqual((await anonymous.request(method, url)).status_code, 401)
        anonymous.cookies.set(settings.SESSION_COOKIE_NAME, "forged-token")
        self.assertEqual((await anonymous.get("/api/claims")).status_code, 401)
        # Attachments are no longer served from a static mount.
        self.assertEqual((await self.client.get(f"/uploads/{claim_id}/x.pdf")).status_code, 404)

        bad = await anonymous.post("/api/auth/login", json={"username": DEMO_OFFICERS[0]["username"], "password": "wrong"})
        self.assertEqual(bad.status_code, 401)
        self.assertNotIn(settings.SESSION_COOKIE_NAME, bad.cookies)
        good = await anonymous.post("/api/auth/login", json={
            "username": DEMO_OFFICERS[0]["username"], "password": DEMO_OFFICERS[0]["password"],
        })
        cookie = good.headers["set-cookie"].lower()
        for attribute in ("httponly", "samesite=strict", "path=/", "secure"):
            self.assertIn(attribute, cookie)
        me = await anonymous.get("/api/auth/me")
        self.assertEqual(me.json(), {"username": "demo.officer", "display_name": "Demo Officer", "role": "officer"})
        async with self.sessions() as session:
            stored = await session.scalar(text("SELECT token_hash FROM officer_sessions LIMIT 1"))
        self.assertNotIn(stored, cookie)
        self.assertEqual((await anonymous.post("/api/auth/logout")).status_code, 204)
        anonymous.cookies.set(settings.SESSION_COOKIE_NAME, good.cookies[settings.SESSION_COOKIE_NAME])
        self.assertEqual((await anonymous.get("/api/claims")).status_code, 401)

    async def test_unsafe_requests_from_other_origins_are_rejected(self):
        claim_id = await self.create_claim()
        stop = f"/api/claims/{claim_id}/investigate/stop"
        rejected = [
            {"Origin": "https://evil.localhost"},
            {"Origin": "null"},
            {"Referer": "https://sibling.localhost/page"},
            {"Origin": "https://evil.localhost", "Referer": "https://localhost/claims"},
        ]
        for headers in rejected:
            with self.subTest(headers=headers):
                for method, url in (("POST", stop), ("POST", "/api/auth/logout"), ("POST", "/api/claims")):
                    response = await self.client.request(method, url, headers=headers)
                    self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual((await self.client.get("/api/auth/me")).status_code, 200)
        # Reads are not checked; the cookie-protected data still needs a session.
        self.assertEqual((await self.client.get("/api/claims", headers={"Origin": "https://evil.localhost"})).status_code, 200)

        with patch.object(settings, "CORS_ORIGINS", ["https://claims.example"]):
            accepted = [
                {"Origin": "https://claims.example"},
                {"Referer": "https://claims.example/claims/1"},
                # The Vite dev proxy keeps the browser's Host, so the request is same-origin.
                {"Origin": "http://127.0.0.1:5173", "Host": "127.0.0.1:5173"},
                # Non-browser clients send neither header.
                {},
            ]
            for headers in accepted:
                with self.subTest(headers=headers):
                    response = await self.client.post(stop, headers=headers)
                    self.assertEqual(response.status_code, 409, response.text)
            self.assertEqual((await self.client.post(stop, headers={"Origin": "http://127.0.0.1:5173"})).status_code, 403)

    async def login(self, username: str, password: str, address: str = "127.0.0.1"):
        client = AsyncClient(transport=ASGITransport(app=app, client=(address, 4000)), base_url="https://localhost")
        async with client:
            return await client.post("/api/auth/login", json={"username": username, "password": password})

    async def test_failed_sign_ins_are_throttled_per_username_and_address(self):
        officer = DEMO_OFFICERS[0]
        for _ in range(auth_module.MAX_FAILURES_PER_USERNAME):
            self.assertEqual((await self.login(officer["username"], "wrong-password")).status_code, 401)
        # Even the right password waits out the window once the username is locked.
        locked = await self.login(officer["username"], officer["password"], address="10.0.0.2")
        self.assertEqual(locked.status_code, 429, locked.text)
        self.assertGreater(int(locked.headers["retry-after"]), 0)
        self.assertEqual((await self.login(DEMO_OFFICERS[1]["username"], DEMO_OFFICERS[1]["password"])).status_code, 200)

        login_throttle.reset()
        for index in range(auth_module.MAX_FAILURES_PER_ADDRESS):
            self.assertEqual((await self.login(f"guess.{index}", "wrong-password", address="10.0.0.9")).status_code, 401)
        self.assertEqual((await self.login(officer["username"], officer["password"], address="10.0.0.9")).status_code, 429)
        self.assertEqual((await self.login(officer["username"], officer["password"], address="10.0.0.3")).status_code, 200)

    async def test_password_checks_run_with_bounded_concurrency(self):
        running = peak = 0
        lock = __import__("threading").Lock()
        verify = auth_module.verify_password

        def slow_verify(password, stored):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            try:
                __import__("time").sleep(0.05)
                return verify(password, stored)
            finally:
                with lock:
                    running -= 1

        with patch.object(auth_module, "verify_password", slow_verify):
            responses = await asyncio.gather(*(
                self.login(f"guess.{index}", "wrong-password", address=f"10.1.0.{index}") for index in range(6)
            ))
        self.assertEqual({response.status_code for response in responses}, {401})
        self.assertEqual(peak, auth_module.MAX_CONCURRENT_HASHES)

        with patch.object(auth_module, "HASH_QUEUE_SECONDS", 0.01), patch.object(auth_module, "MAX_CONCURRENT_HASHES", 1):
            auth_module._hash_slots.clear()
            with patch.object(auth_module, "verify_password", slow_verify):
                responses = await asyncio.gather(*(self.login("guess", "wrong", address=f"10.2.0.{i}") for i in range(3)))
        auth_module._hash_slots.clear()
        self.assertIn(503, [response.status_code for response in responses])

    async def test_open_stream_closes_when_the_session_ends(self):
        claim_id = await self.create_claim()
        self.assertEqual((await self.client.post(f"/api/claims/{claim_id}/investigate")).status_code, 200)
        viewer = await self.signed_in_client(DEMO_OFFICERS[0])
        with patch.object(agent_service, "HEARTBEAT_SECONDS", 0.05):
            stream = asyncio.create_task(viewer.get(f"/api/claims/{claim_id}/stream"))
            await asyncio.sleep(0.3)
            self.assertFalse(stream.done(), "the stream should stay open while the session is valid")
            self.assertEqual((await viewer.post("/api/auth/logout")).status_code, 204)
            response = await asyncio.wait_for(stream, timeout=5)
        self.assertIn(agent_service.SESSION_ENDED, response.text)
        self.assertIn("keep-alive", response.text)
        # The investigation itself carries on for officers who are still signed in.
        self.assertEqual((await self.claim_snapshot(claim_id))["status"], "investigating")
        self.graph.release.set()
        await agent_service.active_runs[claim_id].task

    async def test_expired_sessions_are_rejected(self):
        async with self.sessions() as session:
            await session.execute(text("UPDATE officer_sessions SET expires_at = '2000-01-01 00:00:00'"))
            await session.commit()
        self.assertEqual((await self.client.get("/api/claims")).status_code, 401)

    create_claim_for = completed_claim

    def test_defaults_are_production_safe(self):
        # Blank values stop a developer's .env from filling these in.
        env = {**os.environ, "BIMA_ENV": "", "BIMA_DEMO_ACCOUNTS": "", "BIMA_COOKIE_SECURE": "",
               "BIMA_OFFICER_USERNAME": "", "BIMA_ADMIN_USERNAME": "", "PYTHONDONTWRITEBYTECODE": "1"}
        script = (
            "import json; from backend.config import settings, configured_officers;"
            "print(json.dumps([settings.ENVIRONMENT, settings.DEMO_ACCOUNTS, settings.SESSION_COOKIE_SECURE,"
            " configured_officers()]))"
        )
        root = Path(__file__).resolve().parents[2]
        output = subprocess.run([sys.executable, "-c", script], cwd=root, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(output.stdout), ["production", False, True, []])

    async def test_demo_accounts_need_an_explicit_opt_in(self):
        officer = DEMO_OFFICERS[0]
        for enabled, environment in ((False, "local"), (True, "production"), (False, "production")):
            with self.subTest(enabled=enabled, environment=environment):
                with self.demo_accounts(enabled, environment):
                    await seed_officers(self.sessions)
                # The earlier demo session is revoked and the account cannot sign in.
                self.assertEqual((await self.client.get("/api/auth/me")).status_code, 401)
                anonymous = self.new_client()
                self.addAsyncCleanup(anonymous.aclose)
                login = await anonymous.post("/api/auth/login", json={
                    "username": officer["username"], "password": officer["password"],
                })
                self.assertEqual(login.status_code, 401)
                with self.demo_accounts():
                    await seed_officers(self.sessions)
                self.client = await self.signed_in_client(officer)

    async def test_officers_removed_from_the_configuration_are_disabled(self):
        configured = {"BIMA_OFFICER_USERNAME": "synthetic.reviewer", "BIMA_OFFICER_PASSWORD": "synthetic-reviewer-pass",
                      "BIMA_ADMIN_USERNAME": "", "BIMA_ADMIN_PASSWORD": ""}
        with patch.dict("os.environ", configured), self.demo_accounts(False, "production"):
            await seed_officers(self.sessions)
        self.assertEqual((await self.client.get("/api/claims")).status_code, 401)
        reviewer = await self.signed_in_client({"username": "synthetic.reviewer", "password": "synthetic-reviewer-pass"})
        self.assertEqual((await reviewer.get("/api/auth/me")).json()["username"], "synthetic.reviewer")
        async with self.sessions() as session:
            rows = dict((await session.execute(text("SELECT username, disabled FROM officers"))).all())
            sessions = (await session.execute(text(
                "SELECT o.username FROM officer_sessions s JOIN officers o ON o.id = s.officer_id"))).scalars().all()
        self.assertEqual(rows, {"demo.officer": 1, "demo.admin": 1, "synthetic.reviewer": 0})
        self.assertEqual(sessions, ["synthetic.reviewer"])

    async def test_sessions_of_missing_or_disabled_officers_are_rejected(self):
        self.assertEqual((await self.client.get("/api/claims")).status_code, 200)
        async with self.sessions() as session:
            await session.execute(text("UPDATE officers SET disabled = 1 WHERE username = 'demo.officer'"))
            await session.commit()
        self.assertEqual((await self.client.get("/api/claims")).status_code, 401)
        async with self.sessions() as session:
            await session.execute(text("UPDATE officers SET disabled = 0 WHERE username = 'demo.officer'"))
            await session.commit()
        self.assertEqual((await self.client.get("/api/claims")).status_code, 200)
        async with self.sessions() as session:
            # SQLite does not enforce the foreign key, so a session can outlive its officer row.
            await session.execute(text("DELETE FROM officers WHERE username = 'demo.officer'"))
            await session.commit()
        self.assertEqual((await self.client.get("/api/claims")).status_code, 401)

    async def test_startup_upgrades_older_claims_database(self):
        claim_id = await self.create_claim()
        async with self.engine.begin() as connection:
            await connection.execute(text("DROP TABLE claim_events"))
            await connection.execute(text("ALTER TABLE claims DROP COLUMN document_id_number"))
            await connection.execute(text("ALTER TABLE claims DROP COLUMN investigation_id"))
            await connection.execute(text("ALTER TABLE officers DROP COLUMN disabled"))

        with patch.object(database_module, "engine", self.engine):
            await database_module.init_db()
            await database_module.init_db()

        async with self.sessions() as session:
            claim = await session.get(Claim, claim_id)
            self.assertEqual(claim.vehicle_registration, "KAA 001A")
            self.assertEqual(claim.document_id_number, "")
            self.assertIsNone(claim.investigation_id)
            session.add(ClaimEvent(claim_id=claim_id, event_type="decision_recorded", actor="demo.officer"))
            await session.commit()
        self.assertEqual(len((await self.client.get(f"/api/claims/{claim_id}/events")).json()), 1)
        async with self.sessions() as session:
            self.assertEqual((await session.execute(text("SELECT DISTINCT disabled FROM officers"))).scalars().all(), [0])
