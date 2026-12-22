import unittest
from pathlib import Path

from app.core.auth import FixedWindowRateLimiter
from fastapi import HTTPException


ROOT = Path(__file__).resolve().parents[1]


class ApiAndReleaseTests(unittest.TestCase):
    def test_fixed_window_rate_limiter_rejects_over_limit(self):
        limiter = FixedWindowRateLimiter(limit=2, window_seconds=60)
        limiter.check("owner")
        limiter.check("owner")
        with self.assertRaises(HTTPException) as caught:
            limiter.check("owner")
        self.assertEqual(caught.exception.status_code, 429)

    def test_compose_defines_app_and_postgres(self):
        compose = (
            ROOT / "docker-compose.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("pgvector/pgvector:pg16", compose)
        self.assertIn("app:", compose)
        self.assertIn("postgres:", compose)

    def test_environment_example_has_no_real_secrets(self):
        env = (
            ROOT / ".env.example"
        ).read_text(encoding="utf-8")
        self.assertIn("GROQ_API_KEY=", env)
        self.assertIn("TRIPMATE_AUTH_TOKEN=", env)
        self.assertNotIn("sk-", env)

    def test_api_has_auth_ownership_sse_and_rate_limit(self):
        main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
        auth = (
            ROOT / "app" / "core" / "auth.py"
        ).read_text(encoding="utf-8")
        self.assertIn("user_id_from_token", main)
        self.assertIn("claim_thread", main)
        self.assertIn("rate_limiter.check", main)
        self.assertIn("text/event-stream", main)
        self.assertIn("thread_owners", auth)

    def test_ci_runs_unit_tests_and_small_eval(self):
        ci = (
            ROOT / ".github" / "workflows" / "ci.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("unittest discover", ci)
        self.assertIn("evals/evaluate.py", ci)

    def test_frontend_streams_progress(self):
        script = (
            ROOT / "static" / "script.js"
        ).read_text(encoding="utf-8")
        html = (
            ROOT / "templates" / "index.html"
        ).read_text(encoding="utf-8")
        self.assertIn("streamProgress", script)
        self.assertIn("authToken", html)

    def test_frontend_displays_api_detail_errors(self):
        script = (
            ROOT / "static" / "script.js"
        ).read_text(encoding="utf-8")
        self.assertIn("data.error || data.detail", script)

    def test_groq_model_is_supported_across_llm_clients(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        mcp_client = (ROOT / "mcp_client.py").read_text(encoding="utf-8")
        self.assertIn('model="openai/gpt-oss-20b"', backend)
        self.assertIn('model="openai/gpt-oss-20b"', mcp_client)

    def test_guardrail_and_supervisor_use_json_schema_output(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        self.assertIn(
            'GuardrailOutput,\n        method="json_schema"',
            backend,
        )
        self.assertIn(
            'SupervisorOutput,\n            method="json_schema"',
            backend,
        )

    def test_pdf_export_avoids_global_page_breaks(self):
        script = (
            ROOT / "static" / "script.js"
        ).read_text(encoding="utf-8")
        style = (
            ROOT / "static" / "style.css"
        ).read_text(encoding="utf-8")
        self.assertNotIn('"avoid-all"', script)
        self.assertIn('mode: ["css", "legacy"]', script)
        self.assertNotIn('".result-box tr"', script)
        self.assertIn(
            ".pdf-content.pdf-exporting .result-box table",
            style,
        )


if __name__ == "__main__":
    unittest.main()
