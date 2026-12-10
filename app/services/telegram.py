"""Telegram Bot API client and alert caption. Delivery/queueing lives in app.services.alerts."""
from pathlib import Path

import httpx

from app.models import Event

TITLES = {
    "after_hours": "🚨 After-hours: person detected",
    "person_in_zone": "⚠️ Person in restricted zone",
}
CAPTION_LIMIT = 1024  # Telegram limit for photo captions


def build_caption(event: Event, camera_name: str, description: str | None = None) -> str:
    text = (f"{TITLES.get(event.type, event.type)}\n"
            f"Camera: {camera_name}\n"
            f"Persons: {event.persons} (confidence {event.confidence:.0%})\n"
            f"Time: {event.created_at:%Y-%m-%d %H:%M:%S}\n"
            f"Event #{event.id}")
    if description:
        text += f"\n\n📝 {description}"
    return text[:CAPTION_LIMIT]


class TelegramClient:
    """Thin wrapper over the Bot API (sendPhoto / sendMessage). Plain text only (no parse_mode),
    so model-generated text can't inject formatting or links."""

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
