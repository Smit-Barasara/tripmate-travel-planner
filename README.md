# TripMate

TripMate is a travel-planning prototype built with FastAPI, LangGraph, MCP, and PostgreSQL. It creates itinerary drafts for human review, retrieves travel-policy guidance with source links, and exposes a small offline evaluation suite.

## Requirements

- Python 3.11
- API keys for Groq and any external tools you plan to use
- PostgreSQL with the pgvector extension for persistent checkpoints
- Docker Compose (optional)

## Local setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. For durable checkpoints, also set `DATABASE_URL` to a PostgreSQL connection string. Tavily, AviationStack, and OpenWeather keys enable their respective data sources. Without a configured database, the app uses in-memory checkpoints.

Travel budgets are presented in INR. Foreign-currency estimates use indicative daily rates from the no-key ExchangeRate-API endpoint; if rates are unavailable, unconvertible costs are marked unavailable rather than assigned a made-up INR value.

Run the API:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

## Docker Compose

Copy `.env.example` to `.env`, replace every sample value with locally held credentials, then run:

```powershell
docker compose up --build
```

The Compose stack starts the API and a pgvector-enabled PostgreSQL service.

## Evaluation and tests

```powershell
python -m unittest discover -s tests -v
python evals/evaluate.py
```

The evaluation is offline and heuristic-based; its metrics do not measure live model quality, production latency, token usage, or cost. It writes a local report to `evals/evaluation_report.json`, which is excluded from Git.

## Security notes

Set `TRIPMATE_AUTH_TOKEN` to enable the shared bearer-token gate. The current thread-owner registry and rate limiter are in-memory and process-local; this prototype does not provide per-user accounts or distributed rate limiting. Never commit `.env` or real credentials.

## License and attribution

Licensed under Apache-2.0; see [`LICENSE`](LICENSE). Based on [entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL](https://github.com/entbappy/Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL), reviewed at commit `195ab68`. Changes include async orchestration, human approval flow, policy retrieval, evaluation, and deployment support.
