"""Phase 2 shared retry and parallelism helpers."""

import asyncio
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


async def limited_retry(
    operation: Callable[[], object],
    attempts: int = 2,
    timeout_seconds: float = 20,
) -> T:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            result = operation()
            if hasattr(result, "__await__"):
                return await asyncio.wait_for(result, timeout=timeout_seconds)
            return result
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(0.25 * (attempt + 1))
    if last_error is not None:
        raise last_error
    raise RuntimeError("Operation failed")


def merge_partial_results(
    available: dict,
    unavailable: set[str],
) -> dict:
    return {
        "available": dict(available),
        "tool_status": {
            name: "unavailable" if name in unavailable else "available"
            for name in (
                "flight",
                "hotel",
                "weather",
            )
        },
    }
