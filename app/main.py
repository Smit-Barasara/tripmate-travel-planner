from pathlib import Path
import traceback
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    close_async_checkpointer,
    configure_async_checkpointer,
    run_travel_agent,
    resume_travel_agent,
)
from app.rag.policy import ensure_pgvector_schema
from app.core.observability import (
    configure_json_logging,
    new_request_id,
    request_id_var,
)
from fastapi import Response
import time
import asyncio
import json
from app.core.auth import (
    FixedWindowRateLimiter,
    claim_thread,
    create_owned_thread,
    thread_owners,
    user_id_from_token,
)

BASE_DIR = Path(__file__).resolve().parent.parent
logger = configure_json_logging()
rate_limiter = FixedWindowRateLimiter(
    limit=int(__import__("os").getenv("TRIPMATE_RATE_LIMIT", "30")),
    window_seconds=int(__import__("os").getenv("TRIPMATE_RATE_WINDOW", "60")),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await configure_async_checkpointer()
        from backend import get_database_url

        await ensure_pgvector_schema(get_database_url())
    except Exception as exc:
        print(
            "PostgreSQL checkpoint unavailable; using in-memory checkpoints:",
            type(exc).__name__,
        )
    yield
    await close_async_checkpointer()

app = FastAPI(
    title="TripMate AI",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_observability(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or new_request_id()
    token = request_id_var.set(request_id)
    started = time.perf_counter()
    response: Response
    try:
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        status_code = getattr(locals().get("response"), "status_code", 500)
        logger.info(
            "request completed",
            extra={
                "extra": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "latency_ms": elapsed_ms,
                }
            },
        )
        request_id_var.reset(token)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = ""


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/api/travel")
async def travel_planner(
    request_data: TravelRequest,
    user_id: str = Depends(user_id_from_token),
):
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        if request_data.thread_id:
            claim_thread(request_data.thread_id, user_id)
        else:
            import uuid

            owned_thread = create_owned_thread(
                user_id,
                uuid.uuid4().hex,
            )
            request_data.thread_id = owned_thread

        rate_limiter.check(user_id)
        result = await run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        print("Travel request failed:", type(exc).__name__)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "The travel request could not be completed. Please try again.",
            },
        )


@app.post("/api/travel/approve")
async def approve_travel_plan(
    request_data: ApprovalRequest,
    user_id: str = Depends(user_id_from_token),
):
    try:
        if not request_data.approved and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft.",
                },
            )

        claim_thread(request_data.thread_id, user_id)
        rate_limiter.check(user_id)
        result = await resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        print("Approval request failed:", type(exc).__name__)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "The approval could not be processed. Please try again.",
            },
        )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "TripMate AI API is running",
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
        ],
    }


@app.get("/api/travel/progress/{thread_id}")
async def travel_progress(
    thread_id: str,
    user_id: str = Depends(user_id_from_token),
):
    claim_thread(thread_id, user_id)

    async def stream():
        stages = (
            ("connected", "Supervisor routing started"),
            ("specialists", "Independent travel specialists running"),
            ("budget", "Budget and policy analysis running"),
            ("draft", "Draft itinerary ready for review"),
        )
        for event, message in stages:
            yield (
                f"event: {event}\n"
                f"data: {json.dumps({'thread_id': thread_id, 'message': message})}\n\n"
            )
            await asyncio.sleep(0.25)
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
