import json
import unittest
from pathlib import Path

import evals.evaluate as evaluate


ROOT = Path(__file__).resolve().parents[1]


class OfflineEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(
            (ROOT / "evals" / "evaluation_cases.json").read_text(
                encoding="utf-8"
            )
        )

    def test_exactly_50_labelled_cases(self):
        self.assertEqual(len(self.cases), 50)

    def test_all_required_evaluation_categories_exist(self):
        categories = {case["category"] for case in self.cases}
        self.assertEqual(
            categories,
            {
                "routing",
                "guardrail",
                "retrieval",
                "unanswerable",
                "budget",
            },
        )

    def test_offline_evaluation_runs_without_api_keys(self):
        evaluate.main()
        report = json.loads(
            (ROOT / "evals" / "evaluation_report.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(report["case_count"], 50)
        self.assertIn("routing_accuracy", report)
        self.assertIn("retrieval_recall_at_5", report)
        self.assertIn("citation_correctness", report)
        self.assertIn("p50_latency_ms", report)
        self.assertIn("p95_latency_ms", report)
        self.assertEqual(report["tokens_per_request"], "unavailable")
        self.assertEqual(report["cost_per_request"], "unavailable")

    def test_request_id_and_structured_logging_exist(self):
        main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
        observability = (
            ROOT / "app" / "core" / "observability.py"
        ).read_text(encoding="utf-8")
        self.assertIn("x-request-id", main)
        self.assertIn("JsonFormatter", observability)

    def test_evaluation_report_is_baseline_comparison(self):
        evaluate.main()
        report = json.loads(
            (ROOT / "evals" / "evaluation_report.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertIn(
            "baseline_routing_accuracy",
            report,
        )
        self.assertIn(
            "baseline_winner",
            report,
        )


if __name__ == "__main__":
    unittest.main()
