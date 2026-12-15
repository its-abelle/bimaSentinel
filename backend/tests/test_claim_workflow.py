import asyncio
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.config import settings
from backend.db import database as database_module
from backend.db.database import Base
from backend.db.models import Claim, ClaimEvent
from backend.main import app
from backend.routers import documents, investigation
from backend.services import agent_service, sms_service
from graph.investigation_limits import reserve_model_attempt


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
        self.client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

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

        async def track_subscription(run):
            nonlocal subscribers
            subscribers += 1
            if subscribers == 2:
                subscribed.set()
            async for event in subscribe(run):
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
        decision = {"decision": "REJECT", "reviewer": "Synthetic Officer", "notes": "Reviewed the supporting evidence"}
        for _ in range(2):
            saved = await self.client.post(decision_path, json=decision)
            self.assertEqual(saved.status_code, 200, saved.text)
        conflict = await self.client.post(decision_path, json={"decision": "APPROVE", "reviewer": "Synthetic Officer"})
        self.assertEqual(conflict.status_code, 409)
        events = (await self.client.get(f"{path}/events")).json()
        self.assertEqual([event["event_type"] for event in events], ["investigation_completed", "decision_recorded"])
        completed, decided = events
        self.assertEqual(completed["actor"], "system")
        self.assertEqual(completed["payload"]["recommendation"], "AUTO_APPROVE")
        self.assertEqual(completed["payload"]["overall_risk_level"], "LOW")
        self.assertEqual(decided["actor"], "Synthetic Officer")
        self.assertEqual(decided["payload"]["decision"], "REJECT")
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

        async def track_subscription():
            subscribed.set()
            async for event in subscribe():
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
            claim.final_recommendation = recommendation
            claim.overall_risk_level = risk_level
            await session.commit()
        return claim_id

    async def test_decisions_need_a_reviewer_and_justified_notes(self):
        short = "Looks fine"
        justified = "Checked the abstract, P50 and repair quote."
        cases = [
            ("REJECT", "STANDARD_REVIEW", "LOW", short, 422),
            ("APPROVE", "MANUAL_REVIEW", "MEDIUM", short, 422),
            ("CONDITIONAL", "MANUAL_REVIEW", "HIGH", short, 422),
            ("APPROVE", "MANUAL_REVIEW", "UNKNOWN", "", 422),
            ("CONDITIONAL", "MANUAL_REVIEW", "CRITICAL", justified, 200),
            ("APPROVE", "STANDARD_REVIEW", "LOW", "", 200),
            ("CONDITIONAL", "MANUAL_REVIEW", "MEDIUM", short, 200),
        ]
        for decision, recommendation, risk_level, notes, expected in cases:
            with self.subTest(decision=decision, recommendation=recommendation, risk_level=risk_level):
                claim_id = await self.create_claim_for(recommendation, risk_level)
                path = f"/api/dashboard/claims/{claim_id}/decision"
                response = await self.client.post(path, json={
                    "decision": decision, "reviewer": "Synthetic Officer", "notes": notes,
                })
                self.assertEqual(response.status_code, expected, response.text)
                events = (await self.client.get(f"/api/claims/{claim_id}/events")).json()
                self.assertEqual(len(events), 1 if expected == 200 else 0)
                status = (await self.client.get(f"/api/claims/{claim_id}")).json()["status"]
                self.assertEqual(status, "finalized" if expected == 200 else "completed")

        claim_id = await self.create_claim_for("STANDARD_REVIEW", "LOW")
        anonymous = await self.client.post(f"/api/dashboard/claims/{claim_id}/decision", json={"decision": "APPROVE"})
        self.assertEqual(anonymous.status_code, 422)
        blank = await self.client.post(f"/api/dashboard/claims/{claim_id}/decision",
                                       json={"decision": "APPROVE", "reviewer": "  "})
        self.assertEqual(blank.status_code, 422)
        self.assertEqual((await self.client.get("/api/claims/missing/events")).status_code, 404)

    create_claim_for = completed_claim

    async def test_startup_upgrades_older_claims_database(self):
        claim_id = await self.create_claim()
        async with self.engine.begin() as connection:
            await connection.execute(text("DROP TABLE claim_events"))
            await connection.execute(text("ALTER TABLE claims DROP COLUMN document_id_number"))
            await connection.execute(text("ALTER TABLE claims DROP COLUMN investigation_id"))

        with patch.object(database_module, "engine", self.engine):
            await database_module.init_db()
            await database_module.init_db()

        async with self.sessions() as session:
            claim = await session.get(Claim, claim_id)
            self.assertEqual(claim.vehicle_registration, "KAA 001A")
            self.assertEqual(claim.document_id_number, "")
            self.assertIsNone(claim.investigation_id)
            session.add(ClaimEvent(claim_id=claim_id, event_type="decision_recorded", actor="Synthetic Officer"))
            await session.commit()
        self.assertEqual(len((await self.client.get(f"/api/claims/{claim_id}/events")).json()), 1)
