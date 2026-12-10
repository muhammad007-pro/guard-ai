from datetime import datetime

import numpy as np
import cv2

from app.config import settings
from app.models import Camera, Client, Event
from app.services.camera_manager import manager

CAM = {"name": "Entrance", "source": "http://192.168.1.5:8080/video",
       "zone": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]], "work_start": "09:00", "work_end": "21:00"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["database"] is True


def test_camera_crud(client):
    r = client.post("/api/cameras", json=CAM)
    assert r.status_code == 201
    cam = r.json()
    assert cam["client_id"] == 1 and cam["running"] is False

    assert [c["id"] for c in client.get("/api/cameras").json()] == [cam["id"]]

    r = client.patch(f"/api/cameras/{cam['id']}", json={"name": "Back door", "zone": None})
    assert r.json()["name"] == "Back door" and r.json()["zone"] is None
    assert r.json()["work_start"] == "09:00:00"  # untouched fields stay

    assert client.delete(f"/api/cameras/{cam['id']}").status_code == 204
    assert client.get(f"/api/cameras/{cam['id']}").status_code == 404


def test_camera_validation(client):
    assert client.post("/api/cameras", json={**CAM, "zone": [[0, 0], [1, 1]]}).status_code == 422
    assert client.post("/api/cameras", json={**CAM, "zone": [[0, 0], [2, 0], [1, 1]]}).status_code == 422
    assert client.post("/api/cameras", json={**CAM, "work_end": None}).status_code == 422
    assert client.post("/api/cameras", json={**CAM, "name": ""}).status_code == 422


def test_other_tenant_camera_is_invisible(client, db):
    db.add(Client(id=2, name="Other shop"))
    db.flush()
    db.add(Camera(id=99, client_id=2, name="Secret", source="0"))
    db.commit()
    assert client.get("/api/cameras/99").status_code == 404
    assert all(c["id"] != 99 for c in client.get("/api/cameras").json())
    db.query(Camera).filter_by(id=99).delete()
    db.query(Client).filter_by(id=2).delete()
    db.commit()


def test_events_filter_and_snapshot(client, db):
    cam_id = client.post("/api/cameras", json=CAM).json()["id"]
    snap = settings.snapshot_dir / "t" / "a.jpg"
    snap.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap), np.zeros((10, 10, 3), dtype=np.uint8))
    db.add_all([
        Event(client_id=1, camera_id=cam_id, type="after_hours", persons=1, confidence=0.9,
              snapshot_path="t/a.jpg", created_at=datetime(2026, 1, 1, 23, 0)),
        Event(client_id=1, camera_id=cam_id, type="person_in_zone", persons=2, confidence=0.7,
              created_at=datetime(2026, 1, 2, 12, 0)),
    ])
    db.commit()

    events = client.get("/api/events").json()
    assert [e["type"] for e in events] == ["person_in_zone", "after_hours"]  # newest first
    assert client.get("/api/events?type=after_hours").json()[0]["snapshot_url"].endswith("/snapshot")
    assert len(client.get("/api/events?since=2026-01-02T00:00").json()) == 1
    assert client.get("/api/events?type=fire").status_code == 422

    after_hours = client.get("/api/events?type=after_hours").json()[0]
    r = client.get(after_hours["snapshot_url"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"

    no_snap = client.get("/api/events?type=person_in_zone").json()[0]
    assert no_snap["snapshot_url"] is None
    assert client.get(f"/api/events/{no_snap['id']}/snapshot").status_code == 404


def test_start_stop_lifecycle(client, monkeypatch):
    monkeypatch.setattr(manager, "_detector", object())  # no real model needed: source never opens
    cam_id = client.post("/api/cameras", json={**CAM, "source": "missing_video.mp4"}).json()["id"]

    r = client.post(f"/api/cameras/{cam_id}/start")
    assert r.status_code == 200 and r.json()["running"] is True
    assert client.get(f"/api/cameras/{cam_id}").json()["running"] is True

    r = client.post(f"/api/cameras/{cam_id}/stop")
    assert r.json()["running"] is False
    assert client.get(f"/api/cameras/{cam_id}/stream").status_code == 409


def test_dashboard_pages(client):
    client.post("/api/cameras", json={**CAM, "source": "rtsp://admin:secret@10.0.0.2/stream"})
    page = client.get("/")
    assert page.status_code == 200
    assert "secret" not in page.text and "admin:***@" in page.text  # password masked
    assert client.get("/events?camera_id=&type=").status_code == 200
