from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import ClickEvent, get_db
from security import client_ip

router = APIRouter()


class ClickIn(BaseModel):
    section: str = Field(min_length=1, max_length=40)
    dwell_seconds: float = Field(ge=0, le=3600)


@router.post("/log")
def log_click(click: ClickIn, request: Request, db: Session = Depends(get_db)):
    db.add(ClickEvent(visitor_ip=client_ip(request), section=click.section,
                      dwell_seconds=click.dwell_seconds))
    db.commit()
    return {"status": "click logged"}


@router.get("/stats")
def click_stats(db: Session = Depends(get_db)):
    stats = db.query(
        ClickEvent.section,
        func.count(ClickEvent.id).label("visits"),
        func.avg(ClickEvent.dwell_seconds).label("avg_dwell"),
    ).group_by(ClickEvent.section).all()
    return [{"section": s, "visits": v, "avg_dwell": round(d or 0, 2)} for s, v, d in stats]
