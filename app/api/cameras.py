"""Camera CRUD + start/stop processing + live MJPEG stream."""
import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_client, get_owned_camera
from app.db import get_db
from app.models import Camera, Client
from app.schemas import CameraCreate, CameraRead, CameraStatus, CameraUpdate
from app.services.camera_manager import manager

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


def to_read(camera: Camera) -> CameraRead:
    return CameraRead.model_validate(camera).model_copy(update={"running": manager.is_running(camera.id)})


@router.get("", response_model=list[CameraRead])
def list_cameras(db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    cameras = db.scalars(select(Camera).where(Camera.client_id == client.id).order_by(Camera.id))
    return [to_read(c) for c in cameras]


@router.post("", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
def create_camera(data: CameraCreate, db: Session = Depends(get_db), client: Client = Depends(get_current_client)):
    camera = Camera(client_id=client.id, **data.model_dump())
    db.add(camera)
    db.commit()
    return to_read(camera)


@router.get("/{camera_id}", response_model=CameraRead)
def get_camera(camera: Camera = Depends(get_owned_camera)):
    return to_read(camera)


@router.patch("/{camera_id}", response_model=CameraRead)
def update_camera(data: CameraUpdate, camera: Camera = Depends(get_owned_camera), db: Session = Depends(get_db)):
    for field, value in data.model_dump(exclude_unset=True).items():
        setattr(camera, field, value)
    db.commit()
    manager.restart(camera)  # running worker picks up the new zone/hours/source
    return to_read(camera)


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_camera(camera: Camera = Depends(get_owned_camera), db: Session = Depends(get_db)):
    manager.stop(camera.id)
    db.delete(camera)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{camera_id}/start", response_model=CameraStatus)
def start_camera(camera: Camera = Depends(get_owned_camera)):
    try:
        manager.start(camera)
    except FileNotFoundError as exc:  # model not exported yet
        raise HTTPException(503, str(exc))
    return camera_status(camera)


@router.post("/{camera_id}/stop", response_model=CameraStatus)
def stop_camera(camera: Camera = Depends(get_owned_camera)):
    manager.stop(camera.id)
    return camera_status(camera)


@router.get("/{camera_id}/stream", response_class=StreamingResponse)
async def stream_camera(request: Request, camera: Camera = Depends(get_owned_camera)):
    """Live MJPEG: the browser shows it in a plain <img>. Frames are the analyzed ones (with boxes),
    so what you see is exactly what the AI sees."""
    if not manager.is_running(camera.id):
        raise HTTPException(409, "camera is not running")
    camera_id = camera.id

    async def frames():
        last = None
        while not await request.is_disconnected():
            worker = manager.get(camera_id)
            if worker is None:  # camera was stopped
                break
            jpeg = worker.latest_jpeg()
            if jpeg is not None and jpeg is not last:  # only send new frames
                last = jpeg
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            await asyncio.sleep(0.05)  # async sleep: doesn't block other requests

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/{camera_id}/status", response_model=CameraStatus)
def camera_status(camera: Camera = Depends(get_owned_camera)):
    worker = manager.get(camera.id)
    if worker is None:
        return CameraStatus(camera_id=camera.id, running=False, status="stopped")
    return CameraStatus(camera_id=camera.id, running=True, status=worker.status, error=worker.error,
                        analysis_fps=worker.analysis_fps, events_created=worker.events_created)
