from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from database import Visitor, get_db
from security import client_ip, require_admin

router = APIRouter()


@router.post("/log")
def log_visitor(request: Request, db: Session = Depends(get_db)):
    db.add(Visitor(ip_address=client_ip(request),
                   device=request.headers.get("user-agent", "unknown")[:200]))
    db.commit()
    return {"status": "logged"}


@router.get("/count")
def get_visitor_count(db: Session = Depends(get_db)):
    return {"total_visitors": db.query(Visitor).count()}


@router.get("/recent", dependencies=[Depends(require_admin)])
def get_recent_visitors(db: Session = Depends(get_db)):
    rows = db.query(Visitor).order_by(Visitor.visited_at.desc()).limit(20).all()
    return [{"id": v.id, "ip_address": v.ip_address, "device": v.device,
             "visited_at": v.visited_at.isoformat() + "Z" if v.visited_at else None}
            for v in rows]
