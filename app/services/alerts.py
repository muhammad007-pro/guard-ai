"""Post-event work in ONE background thread: VLM description -> save -> Telegram alert.

Camera workers only put the event in a queue (microseconds) and keep analyzing frames.
Slow or failing external APIs (Gemini, Telegram) can therefore never reduce camera FPS.
"""
import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.db import SessionLocal
from app.models import Event
from app.services.describer import VisionDescriber, load_jpeg
from app.services.telegram import TelegramClient, build_caption

log = logging.getLogger(__name__)


@dataclass
class Alert:
    event: Event          # detached copy (expire_on_commit=False), safe to read in this thread
    camera_name: str
    photo: Path | None


class AlertWorker:
    def __init__(self, telegram: TelegramClient | None = None, describer: VisionDescriber | None = None,
                 max_retries: int = 3, queue_size: int = 100):
        self.telegram = telegram
        self.describer = describer
        self.max_retries = max_retries
        self.queue: queue.Queue[Alert | None] = queue.Queue(maxsize=queue_size)
        self.thread = threading.Thread(target=self._run, daemon=True, name="alert-worker")
        # Stats (read by /health and the benchmark)
        self.sent = self.failed = self.dropped = 0
        self.described = self.describe_failed = 0
        self.vlm_latencies_ms: list[float] = []

    def start(self):
        self.thread.start()

    def stop(self, timeout: float = 5.0):
        try:
            self.queue.put(None, timeout=1)  # sentinel: finish queued work, then exit
        except queue.Full:
            pass
        self.thread.join(timeout)

    # CameraManager event hook: (event, camera_config, snapshot_path)
    def on_event(self, event: Event, cam, snapshot: Path | None):
        try:
            self.queue.put_nowait(Alert(event, cam.name, snapshot))
        except queue.Full:  # better to drop an alert than to block a camera
            self.dropped += 1
            _update_event(event.id, alert_status="dropped")
            log.warning("alert queue full, event %s dropped", event.id)

    def _run(self):
        while (alert := self.queue.get()) is not None:
            try:
                self.process(alert)
            except Exception:  # never let one bad alert kill the thread
                log.exception("alert processing failed for event %s", alert.event.id)

    def process(self, alert: Alert):
        description = self._describe(alert.photo)
        if description:
            _update_event(alert.event.id, description=description)
        if self.telegram:
            ok = self._send_telegram(build_caption(alert.event, alert.camera_name, description), alert.photo)
            self.sent += ok
            self.failed += not ok
            _update_event(alert.event.id, alert_status="sent" if ok else "failed")

    def _describe(self, photo: Path | None) -> str | None:
        """Graceful degradation: any VLM problem -> None, the alert still goes out."""
        if not (self.describer and photo):
            return None
        t0 = time.perf_counter()
        try:
            text = self.describer.describe(load_jpeg(photo))
        except Exception as exc:
            self.describe_failed += 1
            # Log type + HTTP code only: error bodies are not needed and keys must never leak
            log.warning("VLM description failed: %s %s", type(exc).__name__, getattr(exc, "code", ""))
            return None
        self.vlm_latencies_ms.append((time.perf_counter() - t0) * 1000)
        self.described += 1
        return text

    def _send_telegram(self, caption: str, photo: Path | None) -> bool:
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.telegram.send(caption, photo)
                if r.status_code == 200:
                    return True
                if r.status_code == 429:  # rate limited: Telegram tells us how long to wait
                    wait = r.json().get("parameters", {}).get("retry_after", 5)
                elif 400 <= r.status_code < 500:  # bad token / chat id: retrying won't help
                    log.error("telegram rejected alert: %s %s", r.status_code, r.text[:200])
                    return False
                else:
                    wait = 2 ** attempt
            except httpx.HTTPError as exc:  # network down, timeout
                log.warning("telegram attempt %s failed: %s", attempt, type(exc).__name__)
                wait = 2 ** attempt
            if attempt < self.max_retries:
                time.sleep(wait)
        return False


def _update_event(event_id: int, **fields):
    with SessionLocal() as db:
        event = db.get(Event, event_id)
        if event:
            for k, v in fields.items():
                setattr(event, k, v)
            db.commit()
