import logging
from unittest import TestCase

from eval.run import evaluate, load_scenarios

REQUIRED_CATEGORIES = {
    "routine",
    "coverage dispute",
    "police report mismatch",
    "missing documents",
    "stale or conflicting repair quote",
    "claim amount disproportionate to vehicle value",
    "3+ HIGH domains",
    "unavailable source",
}


class EvaluationScenarioTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_scenarios()
        logging.disable(logging.WARNING)
        try:
            cls.report = evaluate(cls.scenarios)
        finally:
            logging.disable(logging.NOTSET)

    def test_scenarios_cover_the_required_cases(self):
        self.assertGreaterEqual(len(self.scenarios), 8)
        self.assertLessEqual(REQUIRED_CATEGORIES, {scenario["category"] for scenario in self.scenarios})
        self.assertEqual(len({scenario["id"] for scenario in self.scenarios}), len(self.scenarios))

    def test_incomplete_scenarios_never_reach_standard_review(self):
        for case in self.report["cases"]:
            incomplete = not case["expected_complete"] or not case["actual_complete"]
            with self.subTest(case=case["id"]):
                if incomplete:
                    self.assertNotEqual(case["actual_routing"], "STANDARD_REVIEW", case)
                if not case["expected_complete"]:
                    self.assertFalse(case["actual_complete"], "scenario expected an evidence gap")
        self.assertEqual(self.report["summary"]["incomplete_routed_to_standard_review"], [])

    def test_every_scenario_routes_as_expected(self):
        failures = [case for case in self.report["cases"] if not case["passed"]]
        self.assertEqual(failures, [])
        escalated = next(case for case in self.report["cases"] if case["category"] == "3+ HIGH domains")
        self.assertIn("HIGH risk", escalated["override_reason"])

    def test_report_is_reproducible_and_traceable(self):
        manifest = self.report["manifest"]
        self.assertRegex(manifest["mock_data_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("graph/aggregator/risk.py", manifest["rule_files_sha256"])
        self.assertEqual(manifest["model_config"]["mode"], "scripted-offline")
        matrix = self.report["confusion_matrix"]["rows_expected_columns_actual"]
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), len(self.scenarios))
        self.assertGreater(self.report["summary"]["evidence_source_share"], 0.8)
        rerun = evaluate(self.scenarios[:1])
        self.assertEqual(rerun["cases"][0], self.report["cases"][0])
