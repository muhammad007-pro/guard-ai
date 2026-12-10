"""Server-rendered dashboard (Jinja2). Thin layer: pages + simple form posts.

Live parts (events feed, health, zone saving) call the same JSON API a React app would use,
so replacing this folder with React later doesn't touch the backend.
"""
import re
from pathlib import Path

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_client, get_owned_camera
from app.db import get_db
from app.models import Camera, Client, Event
from app.rules import EventType
from app.schemas import CameraCreate
from app.services.camera_manager import manager

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


def mask_url(url: str) -> str:
    """Hide passwords in camera URLs: rtsp://admin:secret@ip -> rtsp://admin:***@ip"""
    return re.sub(r"(://[^:/@]+):[^@/]+@", r"\1:***@", url)


templates.env.filters["mask_url"] = mask_url


def _cameras(db: Session, client: Client) -> list[Camera]:
    return list(db.scalars(select(Camera).where(Camera.client_id == client.id).order_by(Camera.id)))


def _back(request: Request) -> RedirectResponse:
    # 303 = "see other": after a POST the browser does a GET (no form re-submit on refresh)
    return RedirectResponse(request.headers.get("referer", "/"), status_code=303)


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    return templates.TemplateResponse(request, "index.html", {
        "client": client, "cameras": _cameras(db, client), "running": manager.is_running, "error": None,
    })


@router.post("/cameras")
def add_camera(request: Request, name: str = Form(...), source: str = Form(...),
               work_start: str = Form(""), work_end: str = Form(""),
               db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    try:  # same validation as the JSON API
        data = CameraCreate(name=name, source=source.strip(), work_start=work_start or None, work_end=work_end or None)
    except ValidationError as exc:
        msg = "; ".join(e["msg"] for e in exc.errors())
        return templates.TemplateResponse(request, "index.html", {
            "client": client, "cameras": _cameras(db, client), "running": manager.is_running, "error": msg,
        }, status_code=400)
    db.add(Camera(client_id=client.id, **data.model_dump()))
    db.commit()
    return RedirectResponse("/", status_code=303)


@router.post("/cameras/{camera_id}/start")
def start(request: Request, camera: Camera = Depends(get_owned_camera)):
    manager.start(camera)
    return _back(request)


@router.post("/cameras/{camera_id}/stop")
def stop(request: Request, camera: Camera = Depends(get_owned_camera)):
    manager.stop(camera.id)
    return _back(request)


@router.post("/cameras/{camera_id}/delete")
def delete(camera: Camera = Depends(get_owned_camera), db: Session = Depends(get_db)):
    manager.stop(camera.id)
    db.delete(camera)
    db.commit()
    return RedirectResponse("/", status_code=303)


@router.get("/cameras/{camera_id}", response_class=HTMLResponse)
def camera_page(request: Request, camera: Camera = Depends(get_owned_camera)):
    return templates.TemplateResponse(request, "camera.html", {
        "camera": camera, "running": manager.is_running(camera.id),
    })


@router.get("/events", response_class=HTMLResponse)
def events_page(request: Request, camera_id: str = "", type: str = "",
                db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    # Form selects send "" for "All", so parse manually instead of declaring int
    camera_id = int(camera_id) if camera_id.isdigit() else None
    q = select(Event).where(Event.client_id == client.id)
    if camera_id:
        q = q.where(Event.camera_id == camera_id)
    if type:
        q = q.where(Event.type == type)
    events = db.scalars(q.order_by(Event.created_at.desc()).limit(100)).all()
    cameras = _cameras(db, client)
    return templates.TemplateResponse(request, "events.html", {
        "events": events, "cameras": cameras, "names": {c.id: c.name for c in cameras},
        "types": [t.value for t in EventType], "camera_id": camera_id, "type": type,
    })
