"""Shared API dependencies."""
from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Camera, Client

DEFAULT_CLIENT_ID = 1


def get_current_client(db: Session = Depends(get_db)) -> Client:
    """Tenant resolution. Demo: always the default client.
    Later: read a JWT / API key and return the client (or dealer) it belongs to."""
    client = db.get(Client, DEFAULT_CLIENT_ID)
    if client is None:
        raise HTTPException(500, "default client missing")
    return client


def get_owned_camera(camera_id: int, db: Session = Depends(get_db),
                     client: Client = Depends(get_current_client)) -> Camera:
    """Load a camera and make sure it belongs to the current tenant (404 otherwise, no data leak)."""
    camera = db.get(Camera, camera_id)
    if camera is None or camera.client_id != client.id:
        raise HTTPException(404, "camera not found")
    return camera
