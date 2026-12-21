# Architecture Decisions

## Async parallel specialists

Problem: Flight, hotel, and weather work can run independently but previously ran sequentially.

Options: Keep sequential routing, add separate LangGraph branches, or gather specialist calls inside one async node.

Decision: Run independent calls with `asyncio.gather` inside the graph and keep the LangGraph route simple.

Evidence: The change removes sequential waits while keeping the state merge deterministic.

Trade-off: This is not three separately schedulable graph nodes, but it provides real concurrency and avoids concurrent state-write complexity.

## Async Postgres checkpoint

Problem: The API used blocking graph and database calls.

Options: Memory-only checkpointer, synchronous PostgresSaver, or AsyncPostgresSaver with an async connection pool.

Decision: Use `AsyncPostgresSaver` with `AsyncConnectionPool`; fall back to `MemorySaver` only when PostgreSQL is unavailable.

Trade-off: Durability requires `DATABASE_URL`, while local development can continue in memory.

## Structured guardrail output

Problem: Guardrail JSON was extracted by brace searching and failed open.

Options: Continue textual parsing, retry text parsing, or validate Pydantic structured output.

Decision: Use Pydantic structured output and retry once; if validation still fails, refuse safely.

## Policy retrieval

Problem: Travel policy answers need verifiable sources and weak evidence must not become confident advice.

Options: Generate from model memory, add web search only, or maintain a reviewed public-document corpus with dense retrieval and citations.

Decision: Start with a 30-document dense-retrieval corpus for five destinations, return source links and retrieval dates, and refuse with "I don't have a reliable source" below a score threshold. Add optional pgvector schema support in PostgreSQL.

Trade-off: TF-IDF similarity is lexical dense retrieval rather than a neural embedding model; it is reproducible and API-free, but semantic recall may be weaker. Real embeddings can replace the vectorizer without changing citation behavior.

## Phase 4 evaluation and observability

Problem: Quality and latency claims cannot be defended without labelled, reproducible evidence.

Options: Add only production tracing, add only unit tests, or combine an offline labelled suite with structured request logs and an explicit baseline.

Decision: Add 50 labelled offline cases, report routing and guardrail accuracy, retrieval recall@5, citation correctness, unanswerable handling, budget labels, and retrieval p50/p95 latency. Add request IDs and JSON logs. Keep token and cost values unavailable unless provider usage data is observed.

Trade-off: Offline heuristics do not prove live LLM quality, but they provide API-key-free CI coverage and prevent fabricated metrics.

## Phase 5 shipping

Problem: The demo needs simple access control, bounded request volume, progress feedback, repeatable infrastructure, and CI.

Options: Add no security and stay local, use a full identity provider, or ship a bearer-token gate and per-thread owner registry.

Decision: Use a shared bearer token for this deployment and bind every thread ID to the authenticated owner. Use an in-memory fixed-window limiter, SSE for progress, Docker Compose for app plus pgvector Postgres, and GitHub Actions for tests and the small evaluation.

Trade-off: A shared deployment token is not per-user identity. It is a simple production gate for the demo, not a substitute for OAuth or JWT account management.
