"""Telegram alerts: a background sender with a queue, retries and rate-limit handling.

Why a queue + separate thread: a slow or failing Telegram API must never freeze camera processing.
Camera workers just put the alert in the queue (microseconds) and continue.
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

log = logging.getLogger(__name__)

TITLES = {
    "after_hours": "🚨 After-hours: person detected",
    "person_in_zone": "⚠️ Person in restricted zone",
}


@dataclass
class Alert:
    event_id: int
    caption: str
    photo: Path | None


def build_caption(event: Event, camera_name: str) -> str:
    return (f"{TITLES.get(event.type, event.type)}\n"
            f"Camera: {camera_name}\n"
            f"Persons: {event.persons} (confidence {event.confidence:.0%})\n"
            f"Time: {event.created_at:%Y-%m-%d %H:%M:%S}\n"
            f"Event #{event.id}")


class TelegramClient:
    """Thin wrapper over the Bot API (sendPhoto / sendMessage)."""

    def __init__(self, token: str, chat_id: str, http: httpx.Client | None = None):
        self.chat_id = chat_id
        self.base = f"https://api.telegram.org/bot{token}"
        self.http = http or httpx.Client(timeout=15)

    def send(self, caption: str, photo: Path | None = None) -> httpx.Response:
        if photo and photo.is_file():
            with photo.open("rb") as f:
                return self.http.post(f"{self.base}/sendPhoto", data={"chat_id": self.chat_id, "caption": caption},
                                      files={"photo": (photo.name, f, "image/jpeg")})
        return self.http.post(f"{self.base}/sendMessage", data={"chat_id": self.chat_id, "text": caption})


class TelegramNotifier:
    def __init__(self, client: TelegramClient, max_retries: int = 3, queue_size: int = 100):
        self.client = client
        self.max_retries = max_retries
        self.queue: queue.Queue[Alert | None] = queue.Queue(maxsize=queue_size)
        self.thread = threading.Thread(target=self._run, daemon=True, name="telegram-sender")
        self.sent = self.failed = self.dropped = 0

    def start(self):
        self.thread.start()

    def stop(self, timeout: float = 5.0):
        self.queue.put(None)  # sentinel: finish what's queued, then exit
        self.thread.join(timeout)

    # Matches CameraManager event hook signature: (event, camera_config, snapshot_path)
    def on_event(self, event: Event, cam, snapshot: Path | None):
        try:
            self.queue.put_nowait(Alert(event.id, build_caption(event, cam.name), snapshot))
        except queue.Full:  # better to drop an alert than to block a camera
            self.dropped += 1
            _set_status(event.id, "dropped")
            log.warning("telegram queue full, alert for event %s dropped", event.id)

    def _run(self):
        while (alert := self.queue.get()) is not None:
            ok = self._deliver(alert)
            self.sent += ok
            self.failed += not ok
            _set_status(alert.event_id, "sent" if ok else "failed")

    def _deliver(self, alert: Alert) -> bool:
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.client.send(alert.caption, alert.photo)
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
                log.warning("telegram attempt %s failed: %s", attempt, exc)
                wait = 2 ** attempt
            if attempt < self.max_retries:
                time.sleep(wait)
        return False


def _set_status(event_id: int, status: str):
    with SessionLocal() as db:
        event = db.get(Event, event_id)
        if event:
            event.alert_status = status
            db.commit()
