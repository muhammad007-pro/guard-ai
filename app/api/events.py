"""List/filter events and serve their snapshots."""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_client
from app.config import settings
from app.db import get_db
from app.models import Client, Event
from app.rules import EventType
from app.schemas import EventRead

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("", response_model=list[EventRead])
def list_events(
    camera_id: int | None = None,
    type: EventType | None = None,
    since: datetime | None = Query(None, description="ISO datetime, e.g. 2026-12-10T08:00"),
    until: datetime | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    client: Client = Depends(get_current_client),
):
    q = select(Event).where(Event.client_id == client.id)  # tenant filter is always applied
    if camera_id is not None:
        q = q.where(Event.camera_id == camera_id)
    if type is not None:
        q = q.where(Event.type == type.value)
    if since is not None:
        q = q.where(Event.created_at >= since)
    if until is not None:
        q = q.where(Event.created_at <= until)
    return db.scalars(q.order_by(Event.created_at.desc()).limit(limit).offset(offset)).all()


def _get_owned_event(event_id: int, db: Session, client: Client) -> Event:
    event = db.get(Event, event_id)
    if event is None or event.client_id != client.id:
        raise HTTPException(404, "event not found")
    return event


@router.get("/{event_id}", response_model=EventRead)
def get_event(event_id: int, db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    return _get_owned_event(event_id, db, client)


@router.get("/{event_id}/snapshot", response_class=FileResponse)
def get_snapshot(event_id: int, db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    event = _get_owned_event(event_id, db, client)
    if not event.snapshot_path:
        raise HTTPException(404, "no snapshot")
    root = settings.snapshot_dir.resolve()
    path = (root / event.snapshot_path).resolve()
    if root not in path.parents or not path.is_file():  # guard against path traversal / missing file
        raise HTTPException(404, "snapshot file missing")
    return FileResponse(path, media_type="image/jpeg")
