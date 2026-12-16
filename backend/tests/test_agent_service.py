import json
from types import SimpleNamespace
from typing import TypedDict
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from langgraph.graph import END, START, StateGraph

from backend.services import agent_service


class TestState(TypedDict, total=False):
    overall_risk_score: int
    final_recommendation: str


class InvestigationStreamTests(IsolatedAsyncioTestCase):
    async def test_persists_output_from_the_streamed_graph(self):
        assess = AsyncMock(return_value={"overall_risk_score": 64})

        async def assess_claim(state: TestState) -> dict:
            return await assess()

        async def recommend(state: TestState) -> dict:
            return {"final_recommendation": "MANUAL_REVIEW"}

        graph = StateGraph(TestState)
        graph.add_node("assess", assess_claim)
        graph.add_node("recommend", recommend)
        graph.add_edge(START, "assess")
        graph.add_edge("assess", "recommend")
        graph.add_edge("recommend", END)

        claim = SimpleNamespace(status="investigating")
        session = AsyncMock()
        session.add = Mock()
        session.execute.return_value = Mock(scalar_one_or_none=Mock(return_value=claim))
        session_context = Mock()
        session_context.return_value = AsyncMock()
        session_context.return_value.__aenter__.return_value = session

        with (
            patch.object(agent_service, "compiled_main", graph.compile()),
            patch.object(agent_service, "async_session", session_context),
        ):
            events = [event async for event in agent_service.run_investigation({"id": "demo"})]

        assess.assert_awaited_once()
        session.commit.assert_awaited_once()
        event = session.add.call_args.args[0]
        self.assertEqual(event.event_type, "investigation_completed")
        self.assertEqual(event.payload["recommendation"], "MANUAL_REVIEW")
        self.assertEqual(event.payload["overall_risk_score"], 64)
        self.assertEqual(claim.overall_risk_score, 64)
        self.assertEqual(claim.final_recommendation, "MANUAL_REVIEW")
        self.assertEqual(claim.status, "completed")
        self.assertEqual(json.loads(events[-1].removeprefix("data: "))["event"], "complete")

    async def test_opening_a_finished_claim_skips_the_graph(self):
        for status in ("completed", "finalized"):
            with self.subTest(status=status), patch.object(agent_service, "compiled_main") as graph:
                claim = {"id": "demo", "status": status}
                events = [event async for event in agent_service.run_investigation(claim)]

            self.assertEqual(len(events), 1)
            self.assertEqual(json.loads(events[0].removeprefix("data: "))["event"], "complete")
            graph.astream_events.assert_not_called()
