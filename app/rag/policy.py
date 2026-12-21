"""Dense-first policy retrieval with weak-evidence fallback."""

import json
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector_async


RETRIEVAL_DATE = "2026-12-21"
CORPUS_PATH = Path(__file__).resolve().parents[2] / "data" / "policy_corpus.json"


class PolicyDocument(BaseModel):
    id: str
    destination: str
    topic: str
    title: str
    source_url: str
    reuse_terms: str
    retrieved_at: str
    text: str


class PolicyCitation(BaseModel):
    document_id: str
    title: str
    source_url: str
    retrieval_date: str
    excerpt: str
    score: float


class PolicyAnswer(BaseModel):
    answer: str
    citations: list[PolicyCitation] = Field(default_factory=list)
    confidence: str


class PolicyRetriever:
    def __init__(self, documents: Iterable[PolicyDocument] | None = None):
        if documents is None:
            documents = self.load_corpus()
        self.documents = list(documents)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
        )
        corpus_text = [
            f"{doc.destination} {doc.topic} {doc.title} {doc.text}"
            for doc in self.documents
        ]
        self.matrix = self.vectorizer.fit_transform(corpus_text)

    @staticmethod
    def load_corpus() -> list[PolicyDocument]:
        raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
        return [PolicyDocument.model_validate(item) for item in raw]

    def retrieve(self, query: str, limit: int = 5) -> list[PolicyCitation]:
        if not query.strip() or not self.documents:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        ranked = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        citations = []
        for index in ranked[:limit]:
            doc = self.documents[index]
            citations.append(
                PolicyCitation(
                    document_id=doc.id,
                    title=doc.title,
                    source_url=doc.source_url,
                    retrieval_date=doc.retrieved_at,
                    excerpt=doc.text[:500],
                    score=float(scores[index]),
                )
            )
        return citations

    def answer_or_unavailable(
        self,
        query: str,
        limit: int = 5,
        minimum_score: float = 0.08,
    ) -> PolicyAnswer:
        citations = self.retrieve(query, limit)
        strong = [
            citation
            for citation in citations
            if citation.score >= minimum_score
        ]
        if not strong:
            return PolicyAnswer(
                answer=(
                    "I don't have a reliable source for that policy question."
                ),
                citations=[],
                confidence="unanswerable",
            )

        lines = [
            "Policy guidance retrieved from the following sources:",
        ]
        for citation in strong:
            lines.append(
                f"- {citation.excerpt} "
                f"[{citation.title}]({citation.source_url}) "
                f"(retrieved {citation.retrieval_date})"
            )
        return PolicyAnswer(
            answer="\n".join(lines),
            citations=strong,
            confidence="supported",
        )


async def ensure_pgvector_schema(database_url: str) -> None:
    """Create one optional pgvector-backed policy table."""
    async with await psycopg.AsyncConnection.connect(
        database_url,
        autocommit=True,
        row_factory=dict_row,
    ) as connection:
        await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await register_vector_async(connection)
        await connection.execute(
            """
            CREATE TABLE IF NOT EXISTS policy_documents (
                id text PRIMARY KEY,
                destination text NOT NULL,
                topic text NOT NULL,
                title text NOT NULL,
                source_url text NOT NULL,
                reuse_terms text NOT NULL,
                retrieved_at text NOT NULL,
                text text NOT NULL,
                embedding vector(384)
            )
            """
        )
