import threading, time, ipaddress
from collections import defaultdict, deque
from ipaddress import IPv4Address, IPv6Address

from fastapi import HTTPException, Request

REQUESTS_LIMIT = 30
WINDOW = 60
RECENT_REQUESTS: dict[str, deque] = defaultdict(deque)
RATE_LOCK = threading.Lock()


def visitor_address(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    fallback = request.client.host if request.client else "local"

    return forwarded.split(",")[-1].strip() or fallback


def rate_limit_key(raw_address: str) -> str:
    try:
        ip_address: IPv4Address | IPv6Address = ipaddress.ip_address(raw_address)
    except ValueError:
        return raw_address

    if ip_address.version == 6:
        return str(ipaddress.ip_network(f"{ip_address}/64", strict=False))

    return str(ip_address)


def check_rate_limit(request: Request) -> None:
    visitor = rate_limit_key(visitor_address(request))

    with RATE_LOCK:
        current_time = time.monotonic()
        history = RECENT_REQUESTS[visitor]

        while history and current_time - history[0] > WINDOW:
            history.popleft()

        if len(history) >= REQUESTS_LIMIT:
            raise HTTPException(429, "Too many lookups. Try again in a minute.")

        history.append(current_time)

        if len(RECENT_REQUESTS) > 5000:
            stale = [
                key
                for key, times in RECENT_REQUESTS.items()
                if not times or current_time - times[-1] > WINDOW
            ]

            for key in stale:
                del RECENT_REQUESTS[key]
