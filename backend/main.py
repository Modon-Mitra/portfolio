import logging
import os

import os


def train_models_if_needed():
    os.makedirs("saved_models", exist_ok=True)
    if not os.path.exists("saved_models/sentiment_model.pkl"):
        print("Training sentiment model...")
        exec(open("models/train_sentiment.py").read())
    if not os.path.exists("saved_models/skill_matcher.pkl"):
        print("Training skill matcher...")
        exec(open("models/train_skill_matcher.py").read())
    if not os.path.exists("saved_models/chatbot.pkl"):
        print("Training chatbot...")
        exec(open("models/train_chatbot.py").read())

train_models_if_needed()

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

import model_store
from database import db_status, init_db
from routes import clicks, comments, ml_routes, visitors
from security import require_admin

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Neither step may stop the API from starting: the AI tools must keep
    # working even if the database is down, and vice versa.
    model_store.load_all()
    init_db()
    yield


app = FastAPI(title="Abhijeet Portfolio API", lifespan=lifespan)

DEFAULT_ORIGINS = [
    "https://aboutmyselfinapage.netlify.app",
    "http://localhost:5500",
    "http://localhost:3000",
    "http://127.0.0.1:5500",
]
# Add more sites without code changes: ALLOWED_ORIGINS="https://a.com,https://b.com"
extra = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=DEFAULT_ORIGINS + extra,
    # Netlify deploy previews, e.g. https://abc123--aboutmyselfinapage.netlify.app
    allow_origin_regex=r"https://[a-z0-9-]+--aboutmyselfinapage\.netlify\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SQLAlchemyError)
async def db_error_handler(request: Request, exc: SQLAlchemyError):
    # Handled inside the CORS middleware, so the browser sees a real error
    # message instead of a confusing "CORS error".
    logging.getLogger("portfolio.db").error("DB error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503,
                        content={"detail": "Database is unavailable right now."})


app.include_router(visitors.router, prefix="/api/visitors", tags=["Visitors"])
app.include_router(comments.router, prefix="/api/comments", tags=["Comments"])
app.include_router(clicks.router, prefix="/api/clicks", tags=["Clicks"])
app.include_router(ml_routes.router, prefix="/api/ml", tags=["ML"])


@app.get("/")
def root():
    return {"status": "Abhijeet Portfolio API running"}


@app.get("/api/health")
def health():
    """Open this URL in a browser to see at a glance what is broken."""
    db = db_status()
    return {"api": "ok", "database": {"ok": db["ok"]}, "models": model_store.status()}


@app.get("/api/admin/health", dependencies=[Depends(require_admin)])
def admin_health():
    """Same as /api/health but includes the database error text."""
    return {"api": "ok", "database": db_status(), "models": model_store.status()}


@app.get("/api/admin/verify", dependencies=[Depends(require_admin)])
def admin_verify():
    return {"ok": True}
