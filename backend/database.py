"""Database setup.

Design goals (these exist because a dead database used to take the whole API
down, including the AI tools that don't need a database at all):

* importing this module NEVER raises, even if DATABASE_URL is missing/wrong
* a database outage only affects the endpoints that really need the database,
  and those answer with a clean JSON 503 instead of a crash
* tables are created lazily and retried, so a database that wakes up late
  (or is fixed later) heals itself without a redeploy
"""
import logging
import os
from datetime import datetime
from urllib.parse import quote, unquote

from dotenv import load_dotenv
from fastapi import HTTPException
from sqlalchemy import (Column, DateTime, Float, Integer, String, Text,
                        create_engine, text)
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()  # real environment variables (Render) always win over .env

log = logging.getLogger("portfolio.db")


def normalize_database_url(url: str) -> str:
    """Make a pasted connection string usable.

    * old-style ``postgres://`` -> ``postgresql://`` (+ explicit psycopg2 driver)
    * a password containing characters such as ``@ # $ & /`` breaks URL
      parsing unless it is percent-encoded; we encode it here so a string
      copied straight from a dashboard keeps working.
    """
    url = (url or "").strip().strip('"').strip("'")
    if not url:
        return ""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if "://" not in url or url.startswith("sqlite"):
        return url
    scheme, rest = url.split("://", 1)
    if scheme == "postgresql":
        # SQLAlchemy 2.1+ treats a bare "postgresql://" as the psycopg v3
        # driver, but requirements.txt installs psycopg2. Be explicit.
        scheme = "postgresql+psycopg2"
    if "@" in rest:
        creds, hostpart = rest.rsplit("@", 1)  # LAST '@' separates host
        if ":" in creds:
            user, password = creds.split(":", 1)
            creds = f"{user}:{quote(unquote(password), safe='')}"
        rest = f"{creds}@{hostpart}"
    return f"{scheme}://{rest}"


DATABASE_URL = normalize_database_url(os.getenv("DATABASE_URL", ""))

engine = None
SessionLocal = None
_engine_error = None

if DATABASE_URL:
    try:
        kwargs = {"pool_pre_ping": True, "pool_recycle": 300}
        if DATABASE_URL.startswith("sqlite"):
            kwargs = {"connect_args": {"check_same_thread": False}}
        engine = create_engine(DATABASE_URL, **kwargs)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    except Exception as exc:  # malformed URL, missing driver, ...
        _engine_error = f"{type(exc).__name__}"
        log.error("Could not create database engine: %s", exc)
else:
    _engine_error = "DATABASE_URL is not set"
    log.error("DATABASE_URL is not set - database features are disabled")

Base = declarative_base()


class Visitor(Base):
    __tablename__ = "visitors"
    id = Column(Integer, primary_key=True, index=True)
    ip_address = Column(String)
    country = Column(String)
    city = Column(String)
    device = Column(String)
    visited_at = Column(DateTime, default=datetime.utcnow)


class Comment(Base):
    __tablename__ = "comments"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    email = Column(String)
    message = Column(Text)
    sentiment = Column(String)
    sentiment_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)


class ClickEvent(Base):
    __tablename__ = "click_events"
    id = Column(Integer, primary_key=True, index=True)
    visitor_ip = Column(String)
    section = Column(String)
    dwell_seconds = Column(Float)
    clicked_at = Column(DateTime, default=datetime.utcnow)


_tables_ready = False


def init_db() -> bool:
    """Create tables if needed. Returns True on success, never raises."""
    global _tables_ready, _engine_error
    if engine is None:
        return False
    try:
        Base.metadata.create_all(bind=engine)
        _tables_ready = True
        _engine_error = None
        return True
    except Exception as exc:
        _tables_ready = False
        _engine_error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        log.error("Database init failed: %s", exc)
        return False


def db_status() -> dict:
    """Light-weight connectivity probe used by /api/health."""
    if engine is None:
        return {"ok": False, "error": _engine_error or "no engine"}
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        if not _tables_ready:
            init_db()
        return {"ok": True, "error": None}
    except Exception as exc:
        return {"ok": False,
                "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"}


def get_db():
    """FastAPI dependency: a session, or a clean 503 if the DB is unusable."""
    if SessionLocal is None:
        raise HTTPException(status_code=503, detail="Database is not configured.")
    if not _tables_ready and not init_db():
        raise HTTPException(status_code=503, detail="Database is unavailable right now.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
