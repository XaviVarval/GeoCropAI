"""Small, bounded per-process throttles for public authentication endpoints."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict, deque

from fastapi import HTTPException, Request, status

_MAX_BUCKETS = 4096
_BUCKETS: OrderedDict[str, deque[float]] = OrderedDict()
_LOCK = threading.Lock()


def _request_ip(request: Request) -> str:
    client = request.client
    return client.host if client is not None and client.host else "unknown"


def _bucket_key(request: Request, action: str, principal: str | None) -> str:
    scope = f"{action}\0{_request_ip(request)}\0{(principal or '').strip().casefold()}"
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()


def enforce_auth_rate_limit(
    request: Request,
    *,
    action: str,
    limit: int,
    window_seconds: int,
    principal: str | None = None,
) -> None:
    """Raise 429 after a sliding-window limit; keep memory bounded and keys hashed."""
    now = time.monotonic()
    key = _bucket_key(request, action, principal)
    retry_after = 0
    with _LOCK:
        bucket = _BUCKETS.pop(key, deque())
        cutoff = now - window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
        else:
            bucket.append(now)
        _BUCKETS[key] = bucket
        if len(_BUCKETS) > _MAX_BUCKETS:
            _BUCKETS.popitem(last=False)

    if retry_after:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Demasiados intentos. Espera antes de volver a intentarlo.",
            headers={"Retry-After": str(retry_after)},
        )


def clear_auth_rate_limit(request: Request, *, action: str, principal: str | None = None) -> None:
    key = _bucket_key(request, action, principal)
    with _LOCK:
        _BUCKETS.pop(key, None)
