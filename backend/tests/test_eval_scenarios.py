import json
import logging
import os
import subprocess
import sys
from pathlib import Path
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
    "conflicting attachments",
    "incomplete attachment",
    "missing check",
    "prompt injection",
    "known severity with a gap",
    "wrong extracted fields",
    "missing extracted fields",
    "no prefilled metadata",
    "mixed text and scanned PDF",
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
        self.assertGreaterEqual(len(self.scenarios), 20)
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

    def test_required_evidence_is_asserted_per_scenario(self):
        for scenario, case in zip(self.scenarios, self.report["cases"], strict=True):
            with self.subTest(case=case["id"]):
                self.assertTrue(scenario.get("required_evidence"), "each scenario declares required evidence")
                self.assertEqual(case["evidence_failures"], [])
        by_id = {case["id"]: case for case in self.report["cases"]}
        self.assertTrue(by_id["routine"]["actual_complete"])
        self.assertEqual(by_id["routine"]["unavailable_evidence"], [])
        self.assertEqual(by_id["critical_fraud_with_gap"]["breakdown"]["fraud"],
                         {"score": 100, "level": "CRITICAL", "complete": False})
        # Attachment readings go through the fake providers: one extraction per attachment.
        self.assertEqual(by_id["injected_instruction_pdf"]["model_requests"], 4)

    def test_completeness_differing_from_the_scenario_fails_the_case(self):
        by_id = {scenario["id"]: scenario for scenario in self.scenarios}
        flipped = [
            {**by_id["routine"], "expected": {**by_id["routine"]["expected"], "complete": False}},
            {**by_id["police_report_mismatch"], "expected": {**by_id["police_report_mismatch"]["expected"], "complete": False}},
        ]
        logging.disable(logging.WARNING)
        try:
            cases = evaluate(flipped)["cases"]
        finally:
            logging.disable(logging.NOTSET)
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertTrue(case["routed_as_expected"])
                self.assertFalse(case["passed"])
                self.assertIn("evidence completeness: expected a gap, got complete", case["evidence_failures"])

    def test_unavailable_items_count_as_incomplete(self):
        from eval.run import check_required_evidence

        self.assertEqual(check_required_evidence(
            [{"domain": "policy", "key": "Coverage Match", "status": "unavailable", "ref": None}],
            [{"domain": "policy", "key": "Coverage Match", "status": "checked", "ref": "POL-001"}],
        ), ["policy: 'Coverage Match' expected checked ref~'POL-001', got [('unavailable', None)]"])
        summary = self.report["summary"]
        self.assertLess(summary["complete_cases"], summary["cases"])
        self.assertEqual(sum(summary["evidence_status_totals"].values()),
                         sum(case["evidence_items"] for case in self.report["cases"]))

    def test_importing_the_harness_changes_nothing(self):
        root = Path(__file__).resolve().parents[2]
        probe = (
            "import json, os\n"
            "before = dict(os.environ)\n"
            "import eval.run\n"
            "from graph.document import tools\n"
            "from graph import llm\n"
            "print(json.dumps({'env_same': before == dict(os.environ), "
            "'llm_real': llm.llm.__module__ == 'graph.llm', 'vision_real': tools.analyze_image.__module__ == 'graph.vision'}))\n"
        )
        env = {**os.environ, "GROQ_API_KEY": "synthetic-probe", "PYTHONDONTWRITEBYTECODE": "1"}
        output = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(output.stdout.strip().splitlines()[-1]),
                         {"env_same": True, "llm_real": True, "vision_real": True})
