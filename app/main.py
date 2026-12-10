"""FastAPI application entry point.

Run:  .venv\\Scripts\\python -m uvicorn app.main:app --port 8000 --timeout-graceful-shutdown 3
      (--timeout-graceful-shutdown: open MJPEG streams never "finish", so don't wait for them on Ctrl+C)
Dashboard: http://127.0.0.1:8000   Docs: http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy import inspect, text

from app.api import cameras, events, system
from app.api.deps import DEFAULT_CLIENT_ID
from app.config import settings
from app.db import Base, SessionLocal, engine
from app.models import Client
from app.services.alerts import AlertWorker
from app.services.camera_manager import manager
from app.services.describer import build_describer
from app.services.telegram import TelegramClient
from app.web import routes as web_routes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# httpx logs full URLs (the Telegram URL contains the bot token); keep third-party loggers quiet
for noisy in ("httpx", "httpx2", "httpcore", "google_genai"):  # google-genai's HTTP client logs as "httpx2"
    logging.getLogger(noisy).setLevel(logging.WARNING)


def init_db():
    """Create tables and the demo tenant. (Production: Alembic migrations instead of create_all.)"""
    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    # Tiny stand-in for a migration: create_all never adds columns to an existing table
    if "description" not in {c["name"] for c in inspect(engine).get_columns("events")}:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE events ADD COLUMN description VARCHAR(500)"))
    with SessionLocal() as db:
        if db.get(Client, DEFAULT_CLIENT_ID) is None:
            db.add(Client(id=DEFAULT_CLIENT_ID, name="Demo Shop"))
            db.commit()


def init_alerts() -> AlertWorker | None:
    """Telegram and VLM are both optional; without them the app still detects and stores events."""
    telegram = None
    if settings.telegram_bot_token and settings.telegram_chat_id:
        telegram = TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id)
    else:
        logging.warning("Telegram not configured: alerts disabled")
    describer = build_describer(settings)
    logging.info("VLM descriptions: %s", describer.name if describer else "off")
    if not (telegram or describer):
        return None
    worker = AlertWorker(telegram, describer)
    worker.start()
    manager.event_hooks.append(worker.on_event)
    return worker


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.alerts = init_alerts()
    yield
    manager.stop_all()  # stop camera threads cleanly on shutdown
    if app.state.alerts:
        manager.event_hooks.remove(app.state.alerts.on_event)
        app.state.alerts.stop()


app = FastAPI(
    title="Guard AI",
    description="AI video security: person detection on existing cameras with Telegram alerts.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(system.router)
app.include_router(cameras.router)
app.include_router(events.router)
app.include_router(web_routes.router)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "web" / "static"), name="static")
