import os
import time
from collections import defaultdict
from fastapi import Header, HTTPException, Request

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "abhijeet@admin2025")

def require_admin(x_admin_password: str = Header(None)):
    if x_admin_password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Unauthorized")

def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host

class RateLimiter:
    def __init__(self, max_calls: int = 10, period: int = 60, limit: int = None, window: int = None):
        self.max_calls = limit if limit is not None else max_calls
        self.period = window if window is not None else period
        self._calls = defaultdict(list)

    def __call__(self, request: Request):
        ip = client_ip(request)
        now = time.time()
        self._calls[ip] = [t for t in self._calls[ip] if now - t < self.period]
        if len(self._calls[ip]) >= self.max_calls:
            raise HTTPException(status_code=429, detail="Too many requests")
        self._calls[ip].append(now)