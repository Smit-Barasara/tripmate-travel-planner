import unittest
from pathlib import Path

from phase1 import (
    approved_draft,
    process_human_review,
    route_human_review,
    route_revision_limit,
)


ROOT = Path(__file__).resolve().parents[1]


class HumanReviewTests(unittest.TestCase):
    def test_rejection_revises_before_returning_to_approval(self):
        state = {"revision_count": 0}
        decision = process_human_review(
            state,
            {"approved": False, "feedback": "Add a cheaper hotel"},
        )

        self.assertFalse(decision["approved"])
        self.assertEqual(decision["revision_count"], 1)
        state.update(decision)
        self.assertEqual(route_human_review(state), "revise")

    def test_revisions_stop_at_three(self):
        state = {"revision_count": 0}
        for expected in (1, 2, 3):
            decision = process_human_review(
                state,
                {"approved": False, "feedback": "Change it"},
            )
            state.update(decision)
            self.assertEqual(state["revision_count"], expected)

        self.assertEqual(route_human_review(state), "revision_limit")

    def test_revision_limit_accepts_or_discards(self):
        self.assertEqual(
            route_revision_limit({"approved": True}),
            "final_agent",
        )
        self.assertEqual(
            route_revision_limit({"approved": False}),
            "discard_agent",
        )

    def test_approval_preserves_draft_exactly(self):
        draft = "# Japan\n\nDo not rewrite this sentence."
        self.assertIs(approved_draft(draft), draft)

    def test_dockerignore_excludes_env_files(self):
        dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn(".env", dockerignore)
        self.assertIn(".env.*", dockerignore)

    def test_frontend_pins_and_sanitizes_markdown(self):
        html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "static" / "script.js").read_text(encoding="utf-8")
        self.assertIn("marked@15.0.12", html)
        self.assertIn("dompurify@3.2.6", html)
        self.assertIn("DOMPurify.sanitize", script)

    def test_tavily_key_is_not_in_remote_url(self):
        source = (ROOT / "mcp_client.py").read_text(encoding="utf-8")
        self.assertNotIn("tavilyApiKey=", source)

    def test_docker_installs_pinned_uv(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("uv==0.14.0", dockerfile)


if __name__ == "__main__":
    unittest.main()
