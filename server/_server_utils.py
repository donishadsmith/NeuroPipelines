import threading, time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

REQUESTS_LIMIT = 30
WINDOW = 60
RECENT_REQUESTS: dict[str, deque] = defaultdict(deque)
RATE_LOCK = threading.Lock()


def visitor_address(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    fallback = request.client.host if request.client else "local"

    return forwarded.split(",")[-1].strip() or fallback


def check_rate_limit(request: Request) -> None:
    visitor = visitor_address(request)

    current_time = time.monotonic()

    with RATE_LOCK:
        history = RECENT_REQUESTS[visitor]
        while history and current_time - history[0] > WINDOW:
            history.popleft()

        if len(history) >= REQUESTS_LIMIT:
            raise HTTPException(429, "Too many lookups. Try again in a minute.")

        history.append(current_time)

        if len(RECENT_REQUESTS) > 5000:
            for key in [k for k, v in RECENT_REQUESTS.items() if not v]:
                del RECENT_REQUESTS[key]
