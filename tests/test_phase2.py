import unittest
from pathlib import Path

from app.core.phase2 import merge_partial_results


ROOT = Path(__file__).resolve().parents[1]


class Phase2Tests(unittest.TestCase):
    def test_app_uses_async_graph_calls(self):
        app = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        self.assertNotIn("nest_asyncio", app)
        self.assertIn("await run_travel_agent", app)
        self.assertIn("await resume_travel_agent", app)
        self.assertIn("travel_graph.ainvoke", backend)

    def test_async_postgres_pool_is_used(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        self.assertIn("AsyncConnectionPool", backend)
        self.assertIn("AsyncPostgresSaver", backend)
        self.assertNotIn("psycopg.connect(", backend)

    def test_independent_agents_are_gathered(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        self.assertIn("asyncio.gather(", backend)
        self.assertIn("parallel_specialists", backend)

    def test_guardrail_and_supervisor_are_structured_and_retry_once(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        self.assertIn("class GuardrailOutput(BaseModel)", backend)
        self.assertIn("class SupervisorOutput(BaseModel)", backend)
        self.assertIn("range(2)", backend)

    def test_forecast_requests_up_to_five_days(self):
        server = (
            ROOT / "custom_weather_mcp_server.py"
        ).read_text(encoding="utf-8")
        self.assertIn("[:40]", server)

    def test_flight_route_arguments_and_untruncated_results(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        self.assertIn('"origin": constraints.get("origin", "")', backend)
        self.assertIn('"destination": constraints.get("destination", "")', backend)
        self.assertNotIn("str(airports)[:3000]", backend)
        self.assertNotIn("str(airlines)[:3000]", backend)

    def test_nest_asyncio_dependency_removed(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertNotIn("nest_asyncio", requirements)

    def test_phase2_architecture_directories_exist(self):
        for folder in (
            "api",
            "graph",
            "agents",
            "tools",
            "rag",
            "core",
        ):
            self.assertTrue((ROOT / "app" / folder).is_dir())

    def test_failed_tool_preserves_partial_plan(self):
        partial = merge_partial_results(
            {"hotel_results": "Available hotel guidance"},
            {"weather"},
        )
        self.assertEqual(
            partial["available"]["hotel_results"],
            "Available hotel guidance",
        )
        self.assertEqual(partial["tool_status"]["weather"], "unavailable")


if __name__ == "__main__":
    unittest.main()
