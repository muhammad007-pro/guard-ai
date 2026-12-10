"""Test setup: isolated temp DB + snapshot dir, Telegram disabled. Must run before `app` is imported."""
import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="guard_ai_test_"))
# Environment variables override values from .env, so real secrets/DB are never touched by tests
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["SNAPSHOT_DIR"] = str(_tmp / "snapshots")
os.environ["TELEGRAM_BOT_TOKEN"] = ""
os.environ["TELEGRAM_CHAT_ID"] = ""
os.environ["VLM_ENABLED"] = "false"  # no network calls in tests; VLM is tested with fakes
os.environ["GEMINI_API_KEY"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Camera, Event  # noqa: E402
from app.services.camera_manager import manager  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as c:  # runs lifespan: creates tables + demo client
        yield c
    manager.stop_all()
    with SessionLocal() as db:  # clean state for the next test
        db.query(Event).delete()
        db.query(Camera).delete()
        db.commit()


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session
