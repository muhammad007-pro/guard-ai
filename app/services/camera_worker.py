"""One background thread per camera: read frames -> analyze -> rules -> store event."""
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Callable

import cv2

from app.config import settings
from app.db import SessionLocal
from app.models import Event
from app.rules import Cooldown, EventType, evaluate
from app.vision.detector import PersonDetector
from app.vision.draw import draw_overlay
from app.vision.motion import MotionGate
from app.vision.pipeline import FrameAnalyzer

log = logging.getLogger(__name__)
RECONNECT_DELAY_SEC = 5


@dataclass(frozen=True)
class CameraConfig:
    """Plain copy of the Camera row, so the thread never touches a DB session it doesn't own."""
    id: int
    client_id: int
    name: str
    source: str
    zone: list | None
    work_start: dtime | None
    work_end: dtime | None


class CameraWorker(threading.Thread):
    def __init__(self, cam: CameraConfig, detector: PersonDetector,
                 on_event: Callable[[Event, CameraConfig, Path | None], None] | None = None):
        super().__init__(daemon=True, name=f"camera-{cam.id}")
        self.cam = cam
        self.on_event = on_event
        self.analyzer = FrameAnalyzer(detector, MotionGate(settings.motion_min_area_ratio), cam.zone)
        self.cooldown = Cooldown(settings.alert_cooldown_sec)
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self.is_file = Path(cam.source).is_file()
        # Public status, read by the API
        self.status = "starting"
        self.error: str | None = None
        self.analysis_fps = 0.0
        self.frames_analyzed = 0  # total, used by benchmarks
        self.events_created = 0

    # ---- control / read API (called from other threads) ----
    def stop(self):
        self._stop_event.set()

    def latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    # ---- thread body ----
    def run(self):
        while not self._stop_event.is_set():
            source = int(self.cam.source) if self.cam.source.isdigit() else self.cam.source
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                self.status, self.error = "reconnecting", f"cannot open source {self.cam.source}"
                log.warning("camera %s: %s", self.cam.id, self.error)
                self._stop_event.wait(RECONNECT_DELAY_SEC)
                continue
            self.status, self.error = "running", None
            try:
                self._process(cap)
            except Exception as exc:  # keep the thread alive on unexpected errors
                log.exception("camera %s crashed", self.cam.id)
                self.status, self.error = "error", str(exc)
                self._stop_event.wait(RECONNECT_DELAY_SEC)
            finally:
                cap.release()
            # Files loop forever (demo). Streams that dropped will reconnect.
        self.status = "stopped"

    def _process(self, cap: cv2.VideoCapture):
        interval = 1.0 / settings.analyze_fps
        frame_period = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25) if self.is_file else 0
        last_analysis = 0.0
        analyzed, fps_window_start = 0, time.monotonic()

        while not self._stop_event.is_set():
            t_read = time.monotonic()
            ok, frame = cap.read()  # live sources: reading every frame keeps the buffer fresh (no lag)
            if not ok:
                if not self.is_file:
                    self.status, self.error = "reconnecting", "stream ended"
                    self._stop_event.wait(RECONNECT_DELAY_SEC)
                return
            if self.is_file:  # play files at real speed, like a live camera
                self._stop_event.wait(max(0.0, frame_period - (time.monotonic() - t_read)))

            now = time.monotonic()
            if now - last_analysis < interval:
                continue
            last_analysis = now

            result = self.analyzer.analyze(frame)
            annotated = draw_overlay(frame, result.detections, self.cam.zone, result.in_zone)
            ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with self._frame_lock:
                    self._latest_jpeg = jpeg.tobytes()

            event_type = evaluate(result, bool(self.cam.zone), datetime.now().time(),
                                  self.cam.work_start, self.cam.work_end)
            if event_type and self.cooldown.allow(event_type):
                self._create_event(event_type, result, annotated)

            analyzed += 1
            self.frames_analyzed += 1
            if now - fps_window_start >= 5:
                self.analysis_fps = round(analyzed / (now - fps_window_start), 2)
                analyzed, fps_window_start = 0, now

    def _create_event(self, event_type: EventType, result, annotated):
        ts = datetime.now()
        rel_path = Path(str(self.cam.id)) / f"{ts:%Y%m%d_%H%M%S_%f}.jpg"
        abs_path = settings.snapshot_dir / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        saved = cv2.imwrite(str(abs_path), annotated)

        with SessionLocal() as db:
            event = Event(
                client_id=self.cam.client_id, camera_id=self.cam.id, type=event_type.value,
                persons=len(result.detections), confidence=max(d.conf for d in result.detections),
                snapshot_path=rel_path.as_posix() if saved else None, created_at=ts,
            )
            db.add(event)
            db.commit()
        self.events_created += 1
        log.info("camera %s: event %s #%s", self.cam.id, event_type.value, event.id)

        if self.on_event:
            try:
                self.on_event(event, self.cam, abs_path if saved else None)
            except Exception:
                log.exception("on_event hook failed")
