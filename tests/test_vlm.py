"""VLM descriptions: fake describers and a fake Gemini client. No network in CI."""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np

from app.db import SessionLocal
from app.models import Camera, Event
from app.services.alerts import Alert, AlertWorker
from app.services.describer import (GeminiDescriber, VisionDescriber, build_describer, build_prompt, clean_text,
                                    load_jpeg)
from app.services.telegram import TelegramClient


class FakeDescriber(VisionDescriber):
    name = "fake"

    def __init__(self, text=None, error=None):
        self.text, self.error, self.calls = text, error, 0

    def describe(self, jpeg: bytes) -> str:
        self.calls += 1
        assert jpeg[:2] == b"\xff\xd8"  # got a real JPEG
        if self.error:
            raise self.error
        return self.text


def write_snapshot(tmp_path: Path, w=1280, h=720) -> Path:
    path = tmp_path / "snap.jpg"
    cv2.imwrite(str(path), np.zeros((h, w, 3), dtype=np.uint8))
    return path


def make_event(client) -> Event:
    """Create camera + event rows; `client` fixture makes sure tables exist and are cleaned afterwards."""
    with SessionLocal() as db:
        cam = Camera(client_id=1, name="Entrance", source="0")
        db.add(cam)
        db.flush()
        event = Event(client_id=1, camera_id=cam.id, type="after_hours", persons=1, confidence=0.9,
                      created_at=datetime(2026, 12, 10, 23, 0))
        db.add(event)
        db.commit()
        return event


def telegram_spy():
    sent = []

    def handler(request: httpx.Request):
        sent.append(request.read())
        return httpx.Response(200, json={"ok": True})
    return TelegramClient("TOKEN", "42", http=httpx.Client(transport=httpx.MockTransport(handler))), sent


# ---- prompt / helpers ----
def test_prompt_language_and_privacy_rules():
    uz, en = build_prompt("uz"), build_prompt("en")
    assert "Uzbek" in uz and "English" in en
    for forbidden in ("identity", "age", "gender", "ethnicity"):
        assert forbidden in en  # the model is told NOT to guess these


def test_clean_text_collapses_and_truncates():
    assert clean_text('  "A person\n is walking."  ') == "A person is walking."
    assert len(clean_text("word " * 200)) == 300


def test_load_jpeg_downscales_large_snapshots(tmp_path):
    img = cv2.imdecode(np.frombuffer(load_jpeg(write_snapshot(tmp_path)), np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) == 640


# ---- factory: graceful degradation ----
def test_factory_returns_none_when_disabled_or_no_key():
    assert build_describer(SimpleNamespace(vlm_enabled=False, gemini_api_key="k")) is None
    assert build_describer(SimpleNamespace(vlm_enabled=True, gemini_api_key="")) is None


# ---- Gemini implementation with a fake SDK client ----
def test_gemini_describer_calls_sdk_and_cleans_text():
    captured = {}

    def generate_content(model, contents, config):
        captured.update(model=model, contents=contents, config=config)
        return SimpleNamespace(text='  "A person is standing near the door."\n')

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    d = GeminiDescriber("key", "gemini-3.5-flash-lite", "uz", client=fake_client)
    assert d.describe(b"\xff\xd8jpeg") == "A person is standing near the door."
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert "Uzbek" in captured["contents"][1]
    assert captured["config"].max_output_tokens == 200


def test_gemini_empty_response_raises():
    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=None)))
    d = GeminiDescriber("key", "m", client=fake_client)
    try:
        d.describe(b"\xff\xd8")
        assert False, "should raise"
    except RuntimeError:
        pass


# ---- alert worker: describe -> save -> telegram ----
def test_description_is_saved_and_sent_in_caption(client, tmp_path):
    event = make_event(client)
    telegram, sent = telegram_spy()
    worker = AlertWorker(telegram, FakeDescriber("A person is holding a bag."))
    worker.process(Alert(event, "Entrance", write_snapshot(tmp_path)))

    with SessionLocal() as db:
        saved = db.get(Event, event.id)
        assert saved.description == "A person is holding a bag."
        assert saved.alert_status == "sent"
    assert "A person is holding a bag." in sent[0].decode("utf-8", "ignore")
    assert worker.described == 1 and len(worker.vlm_latencies_ms) == 1

    api_event = client.get(f"/api/events/{event.id}").json()
    assert api_event["description"] == "A person is holding a bag."
    assert "A person is holding a bag." in client.get("/events").text


def test_vlm_failure_still_sends_alert(client, tmp_path):
    event = make_event(client)
    telegram, sent = telegram_spy()
    worker = AlertWorker(telegram, FakeDescriber(error=TimeoutError("vlm timeout")))
    worker.process(Alert(event, "Entrance", write_snapshot(tmp_path)))

    with SessionLocal() as db:
        saved = db.get(Event, event.id)
        assert saved.description is None and saved.alert_status == "sent"
    assert len(sent) == 1 and "📝".encode() not in sent[0]
    assert worker.describe_failed == 1


def test_vlm_only_without_telegram(client, tmp_path):
    event = make_event(client)
    worker = AlertWorker(telegram=None, describer=FakeDescriber("A person is walking."))
    worker.process(Alert(event, "Entrance", write_snapshot(tmp_path)))
    with SessionLocal() as db:
        saved = db.get(Event, event.id)
        assert saved.description == "A person is walking." and saved.alert_status == "none"


def test_no_snapshot_skips_vlm(client):
    event = make_event(client)
    describer = FakeDescriber("unused")
    AlertWorker(None, describer).process(Alert(event, "Entrance", None))
    assert describer.calls == 0


def test_camera_is_not_blocked_by_slow_vlm(client, tmp_path):
    """on_event only enqueues: it returns immediately even if the VLM would take seconds."""
    import time

    class SlowDescriber(FakeDescriber):
        def describe(self, jpeg):
            time.sleep(2)
            return "late"

    event = make_event(client)
    worker = AlertWorker(None, SlowDescriber())  # thread not started: we only measure the enqueue
    t0 = time.perf_counter()
    worker.on_event(event, SimpleNamespace(name="Entrance"), write_snapshot(tmp_path))
    assert time.perf_counter() - t0 < 0.05
    assert worker.queue.qsize() == 1
