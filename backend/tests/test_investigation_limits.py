from concurrent.futures import ThreadPoolExecutor
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from graph.investigation_limits import (
    InvestigationBudget,
    InvestigationCancelled,
    InvestigationLimitReached,
    active_budget,
    reserve_model_attempt,
    should_run_tools,
)
from graph.llm import invoke_with_fallback, summarize_with_fallback


def tool_request(number, call_id):
    return AIMessage(content="", tool_calls=[{"name": "lookup", "args": {"number": number}, "id": call_id}])


class InvestigationLimitTests(TestCase):
    def setUp(self):
        self.budget = InvestigationBudget()
        token = active_budget.set(self.budget)
        self.addCleanup(active_budget.reset, token)

    def test_exact_tool_repeats_stop_and_new_requests_are_bounded(self):
        first = tool_request(1, "first")
        repeated = tool_request(1, "different-id")
        self.assertTrue(should_run_tools([first]))
        self.assertFalse(should_run_tools([first, repeated]))
        with patch("graph.investigation_limits.MAX_TOOL_ROUNDS", 1):
            with self.assertRaises(InvestigationLimitReached):
                should_run_tools([first, tool_request(2, "new")])

    def test_model_fallback_has_at_most_three_attempts(self):
        client = Mock()
        client.bind_tools.return_value = client
        client.invoke.side_effect = RuntimeError("Unreachable model")
        choices = (("groq", ["one", "two", "three", "four"]),)
        with patch("graph.llm.model_fallbacks", return_value=choices), patch("graph.llm.llm", return_value=client):
            with self.assertLogs("pyrmyd.nodes", level="WARNING"), self.assertRaises(InvestigationLimitReached):
                invoke_with_fallback([], default_provider="groq", tools=[])
            self.assertEqual(summarize_with_fallback([]), "")
        self.assertEqual(client.invoke.call_count, 3)
        self.assertEqual(self.budget.attempts, 3)

    def test_parallel_workers_share_the_claim_budget(self):
        budget = InvestigationBudget(max_attempts=3)

        def attempt():
            try:
                budget.reserve_attempt()
                return True
            except InvestigationLimitReached:
                return False

        with ThreadPoolExecutor() as pool:
            self.assertEqual(sum(pool.map(lambda _: attempt(), range(12))), 3)
        self.budget.cancelled.set()
        with patch("graph.llm.llm") as create_client, self.assertRaises(InvestigationCancelled):
            invoke_with_fallback([], default_provider="groq", tools=[])
        create_client.return_value.bind_tools.return_value.invoke.assert_not_called()


class LangGraphBudgetTests(IsolatedAsyncioTestCase):
    async def test_nested_synchronous_graph_uses_the_live_budget(self):
        def check(state):
            reserve_model_attempt()
            reserve_model_attempt()
            return state

        inner = StateGraph(dict)
        inner.add_node("check", check)
        inner.add_edge(START, "check")
        inner.add_edge("check", END)
        compiled_inner = inner.compile()

        def run_check(state):
            return compiled_inner.invoke(state)

        outer = StateGraph(dict)
        outer.add_node("run_check", run_check)
        outer.add_edge(START, "run_check")
        outer.add_edge("run_check", END)

        budget = InvestigationBudget(max_attempts=1)
        token = active_budget.set(budget)
        try:
            with self.assertRaises(InvestigationLimitReached):
                async for _ in outer.compile().astream_events({}, version="v2"):
                    pass
        finally:
            active_budget.reset(token)

        self.assertEqual(budget.attempts, 1)


class AttachmentAuthorizationTests(TestCase):
    def test_reads_fail_closed_without_an_investigation(self):
        from graph.document.tools import read_pdf_document
        from graph.investigation_limits import attachment_error

        self.assertIsNone(active_budget.get())
        with patch.dict("os.environ", {"BIMA_ALLOW_UNREGISTERED_ATTACHMENTS": ""}):
            self.assertIn("No investigation", attachment_error(__file__))
            with patch("graph.pdf.subprocess.Popen") as worker:
                result = read_pdf_document.invoke({"file_path": __file__.replace(".py", ".pdf")})
            worker.assert_not_called()
            self.assertIn("No investigation", result)
        # Notebooks and developer tools opt in explicitly.
        with patch.dict("os.environ", {"BIMA_ALLOW_UNREGISTERED_ATTACHMENTS": "1"}):
            self.assertIsNone(attachment_error(__file__))
        token = active_budget.set(InvestigationBudget())
        try:
            with patch.dict("os.environ", {"BIMA_ALLOW_UNREGISTERED_ATTACHMENTS": "1"}):
                # Inside an investigation only the claim's registered attachments are readable.
                self.assertIn("outside the claim", attachment_error(__file__))
        finally:
            active_budget.reset(token)
