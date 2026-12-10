"""Telegram delivery tests with a fake HTTP transport (no network, no real token)."""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx

from app.services import alerts
from app.services.alerts import AlertWorker
from app.services.telegram import TelegramClient, build_caption

EVENT = SimpleNamespace(id=7, type="after_hours", persons=2, confidence=0.91, created_at=datetime(2026, 12, 10, 23, 15))


def make_worker(handler, retries=3):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return AlertWorker(TelegramClient("TOKEN", "42", http=http), max_retries=retries)


def test_caption_contains_key_facts():
    text = build_caption(EVENT, "Entrance")
    assert "After-hours" in text and "Entrance" in text and "91%" in text and "#7" in text
    assert "📝" not in text


def test_caption_includes_description_and_respects_limit():
    assert build_caption(EVENT, "Entrance", "A person is holding a bag.").endswith("📝 A person is holding a bag.")
    assert len(build_caption(EVENT, "Entrance", "x" * 2000)) == 1024


def test_sends_photo_when_snapshot_exists(tmp_path: Path):
    photo = tmp_path / "snap.jpg"
    photo.write_bytes(b"\xff\xd8fakejpeg")
    seen = {}

    def handler(request: httpx.Request):
        seen["path"] = request.url.path
        seen["body"] = request.read()
        return httpx.Response(200, json={"ok": True})

    assert make_worker(handler)._send_telegram("hello", photo)
    assert seen["path"].endswith("/sendPhoto")
    assert b"fakejpeg" in seen["body"] and b"hello" in seen["body"]


def test_falls_back_to_text_without_photo():
    paths = []
    worker = make_worker(lambda r: paths.append(r.url.path) or httpx.Response(200, json={"ok": True}))
    assert worker._send_telegram("hello", None)
    assert paths[0].endswith("/sendMessage")


def test_retries_on_server_error(monkeypatch):
    monkeypatch.setattr(alerts.time, "sleep", lambda s: None)  # no real waiting in tests
    responses = iter([httpx.Response(502), httpx.Response(200, json={"ok": True})])
    assert make_worker(lambda r: next(responses))._send_telegram("x", None)


def test_no_retry_on_bad_token(monkeypatch):
    monkeypatch.setattr(alerts.time, "sleep", lambda s: None)
    calls = []
    worker = make_worker(lambda r: calls.append(1) or httpx.Response(401, json={"ok": False}))
    assert not worker._send_telegram("x", None)
    assert len(calls) == 1  # 4xx (except 429) is permanent: don't hammer the API
