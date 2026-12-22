import asyncio
import json
import unittest
from pathlib import Path

from app.rag.policy import PolicyRetriever


ROOT = Path(__file__).resolve().parents[1]


class PolicyRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = PolicyRetriever()

    def test_corpus_has_20_to_40_documents(self):
        documents = json.loads(
            (ROOT / "data" / "policy_corpus.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertGreaterEqual(len(documents), 20)
        self.assertLessEqual(len(documents), 40)

    def test_corpus_covers_3_to_5_destinations(self):
        documents = json.loads(
            (ROOT / "data" / "policy_corpus.json").read_text(
                encoding="utf-8"
            )
        )
        destinations = {item["destination"] for item in documents}
        self.assertGreaterEqual(len(destinations), 3)
        self.assertLessEqual(len(destinations), 5)

    def test_documents_have_source_retrieval_and_reuse_metadata(self):
        documents = json.loads(
            (ROOT / "data" / "policy_corpus.json").read_text(
                encoding="utf-8"
            )
        )
        for document in documents:
            self.assertTrue(document["source_url"].startswith("https://"))
            self.assertTrue(document["retrieved_at"])
            self.assertTrue(document["reuse_terms"])

    def test_policy_retrieval_returns_cited_answer(self):
        answer = self.retriever.answer_or_unavailable(
            "Japan visa entry requirements"
        )
        self.assertEqual(answer.confidence, "supported")
        self.assertTrue(answer.citations)
        self.assertIn(answer.citations[0].source_url, answer.answer)

    def test_policy_retrieval_fails_safe_on_unknown_topic(self):
        answer = self.retriever.answer_or_unavailable(
            "zqvxj nonsense interplanetary lunar quantum"
        )
        self.assertEqual(answer.confidence, "unanswerable")
        self.assertIn("I don't have a reliable source", answer.answer)
        self.assertEqual(answer.citations, [])

    def test_policy_agent_is_in_graph_and_corpus_is_dense(self):
        backend = (ROOT / "backend.py").read_text(encoding="utf-8")
        policy = (ROOT / "app" / "rag" / "policy.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("policy_agent", backend)
        self.assertIn("TfidfVectorizer", policy)
        self.assertIn("cosine_similarity", policy)


if __name__ == "__main__":
    unittest.main()
