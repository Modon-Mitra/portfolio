import os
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