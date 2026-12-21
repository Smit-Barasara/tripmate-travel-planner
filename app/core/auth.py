"""Bearer-token authentication and per-user thread ownership."""

import os
import secrets
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, status


AUTH_TOKEN = os.getenv("TRIPMATE_AUTH_TOKEN", "").strip()
thread_owners: dict[str, str] = {}


def user_id_from_token(
    authorization: str | None = Header(default=None),
) -> str:
    if not AUTH_TOKEN:
        return "local-user"
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    token = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(token, AUTH_TOKEN):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        )
    return "owner"


def create_owned_thread(user_id: str, suffix: str) -> str:
    thread_id = f"{user_id}_{suffix}"
    thread_owners[thread_id] = user_id
    return thread_id


def claim_thread(thread_id: str, user_id: str) -> None:
    existing_owner = thread_owners.get(thread_id)
    if existing_owner is not None and existing_owner != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This travel thread belongs to another user.",
        )
    thread_owners[thread_id] = user_id


class FixedWindowRateLimiter:
    def __init__(self, limit: int = 30, window_seconds: int = 60):
        self.limit = limit
        self.window_seconds = window_seconds
        self.requests: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        events = self.requests[key]
        while events and now - events[0] >= self.window_seconds:
            events.popleft()
        if len(events) >= self.limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded.",
            )
        events.append(now)
