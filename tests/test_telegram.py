"""Telegram sender tests with a fake HTTP transport (no network, no real token)."""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx

from app.services import telegram
from app.services.telegram import Alert, TelegramClient, TelegramNotifier, build_caption


def make_notifier(handler, retries=3):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return TelegramNotifier(TelegramClient("TOKEN", "42", http=http), max_retries=retries)


def test_caption_contains_key_facts():
    event = SimpleNamespace(id=7, type="after_hours", persons=2, confidence=0.91,
                            created_at=datetime(2026, 12, 10, 23, 15, 0))
    text = build_caption(event, "Entrance")
    assert "After-hours" in text and "Entrance" in text and "91%" in text and "#7" in text


def test_sends_photo_when_snapshot_exists(tmp_path: Path):
    photo = tmp_path / "snap.jpg"
    photo.write_bytes(b"\xff\xd8fakejpeg")
    seen = {}

    def handler(request: httpx.Request):
        seen["path"] = request.url.path
        seen["body"] = request.read()
        return httpx.Response(200, json={"ok": True})

    assert make_notifier(handler)._deliver(Alert(1, "hello", photo))
    assert seen["path"].endswith("/sendPhoto")
    assert b"fakejpeg" in seen["body"] and b"hello" in seen["body"]


def test_falls_back_to_text_without_photo():
    paths = []
    notifier = make_notifier(lambda r: paths.append(r.url.path) or httpx.Response(200, json={"ok": True}))
    assert notifier._deliver(Alert(1, "hello", None))
    assert paths[0].endswith("/sendMessage")


def test_retries_on_server_error(monkeypatch):
    monkeypatch.setattr(telegram.time, "sleep", lambda s: None)  # no real waiting in tests
    responses = iter([httpx.Response(502), httpx.Response(200, json={"ok": True})])
    assert make_notifier(lambda r: next(responses))._deliver(Alert(1, "x", None))


def test_no_retry_on_bad_token(monkeypatch):
    monkeypatch.setattr(telegram.time, "sleep", lambda s: None)
    calls = []
    notifier = make_notifier(lambda r: calls.append(1) or httpx.Response(401, json={"ok": False}))
    assert not notifier._deliver(Alert(1, "x", None))
    assert len(calls) == 1  # 4xx (except 429) is permanent: don't hammer the API
