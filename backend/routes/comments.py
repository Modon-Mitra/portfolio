from typing import Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import model_store
from database import Comment, get_db
from security import RateLimiter, client_ip, require_admin

router = APIRouter()
limiter = RateLimiter(limit=5, window=600)  # 5 messages / 10 min / visitor


class CommentIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: Optional[str] = Field(default="", max_length=120)
    message: str = Field(min_length=1, max_length=2000)


def public_view(c: Comment) -> dict:
    """What any visitor may see. Never includes the e-mail address."""
    return {
        "id": c.id,
        "name": c.name,
        "message": c.message,
        "sentiment": c.sentiment,
        "created_at": c.created_at.isoformat() + "Z" if c.created_at else None,
    }


@router.post("/add")
def add_comment(comment: CommentIn, request: Request, db: Session = Depends(get_db)):
    limiter.check(client_ip(request))
    name, message = comment.name.strip(), comment.message.strip()
    if not name or not message:
        from fastapi import HTTPException
        raise HTTPException(status_code=422, detail="Name and message are required.")

    sentiment, score = "Neutral", 0.5
    model = model_store.get("sentiment")
    if model is not None:
        try:  # a model problem must never stop a message from being saved
            sentiment = str(model.predict([message])[0])
            score = float(max(model.predict_proba([message])[0]))
        except Exception:
            sentiment, score = "Neutral", 0.5

    row = Comment(name=name, email=(comment.email or "").strip(), message=message,
                  sentiment=sentiment, sentiment_score=round(score, 3))
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"status": "Comment saved", "id": row.id, "sentiment": sentiment}


@router.get("/all")
def get_comments(db: Session = Depends(get_db)):
    rows = db.query(Comment).order_by(Comment.created_at.desc()).limit(100).all()
    return [public_view(c) for c in rows]


@router.get("/admin/all", dependencies=[Depends(require_admin)])
def get_comments_admin(db: Session = Depends(get_db)):
    rows = db.query(Comment).order_by(Comment.created_at.desc()).all()
    return [{**public_view(c), "email": c.email, "sentiment_score": c.sentiment_score}
            for c in rows]


@router.delete("/delete/{comment_id}", dependencies=[Depends(require_admin)])
def delete_comment(comment_id: int, db: Session = Depends(get_db)):
    row = db.query(Comment).filter(Comment.id == comment_id).first()
    if not row:
        return {"status": "not found"}
    db.delete(row)
    db.commit()
    return {"status": "deleted"}
