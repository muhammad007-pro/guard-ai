"""Starts/stops camera workers. One shared detector (one ONNX session) for all cameras saves RAM."""
import threading
from pathlib import Path
from typing import Callable

from app.config import settings
from app.models import Camera, Event
from app.services.camera_worker import CameraConfig, CameraWorker
from app.vision.detector import PersonDetector

EventHook = Callable[[Event, CameraConfig, Path | None], None]


class CameraManager:
    def __init__(self):
        self._workers: dict[int, CameraWorker] = {}
        self._detector: PersonDetector | None = None
        self._lock = threading.Lock()
        self.event_hooks: list[EventHook] = []  # e.g. Telegram notifier (Phase 3)

    @property
    def detector(self) -> PersonDetector:
        """Lazy load: the API starts fast and uses little RAM until a camera is started."""
        if self._detector is None:
            self._detector = PersonDetector(settings.model_path, settings.img_size, settings.conf_threshold)
        return self._detector

    @property
    def model_loaded(self) -> bool:
        return self._detector is not None

    def _dispatch(self, event: Event, cam: CameraConfig, snapshot: Path | None):
        for hook in self.event_hooks:
            hook(event, cam, snapshot)

    def is_running(self, camera_id: int) -> bool:
        w = self._workers.get(camera_id)
        return w is not None and w.is_alive()

    def get(self, camera_id: int) -> CameraWorker | None:
        return self._workers.get(camera_id) if self.is_running(camera_id) else None

    def start(self, camera: Camera) -> CameraWorker:
        with self._lock:
            if self.is_running(camera.id):
                return self._workers[camera.id]
            cfg = CameraConfig(camera.id, camera.client_id, camera.name, camera.source,
                               camera.zone, camera.work_start, camera.work_end)
            worker = CameraWorker(cfg, self.detector, on_event=self._dispatch)
            worker.start()
            self._workers[camera.id] = worker
            return worker

    def stop(self, camera_id: int, timeout: float = 5.0) -> bool:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is None:
            return False
        worker.stop()
        worker.join(timeout)
        return True

    def restart(self, camera: Camera):
        """Apply new settings (zone, hours, source) to a running camera."""
        if self.is_running(camera.id):
            self.stop(camera.id)
            self.start(camera)

    def running_count(self) -> int:
        return sum(1 for cid in list(self._workers) if self.is_running(cid))

    def stop_all(self):
        for cid in list(self._workers):
            self.stop(cid)


manager = CameraManager()
