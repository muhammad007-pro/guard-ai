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

from app.api import cameras, events, system
from app.api.deps import DEFAULT_CLIENT_ID
from app.config import settings
from app.db import Base, SessionLocal, engine
from app.models import Client
from app.services.camera_manager import manager
from app.services.telegram import TelegramClient, TelegramNotifier
from app.web import routes as web_routes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs full URLs, which contain the bot token


def init_db():
    """Create tables and the demo tenant. (Production: Alembic migrations instead of create_all.)"""
    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if db.get(Client, DEFAULT_CLIENT_ID) is None:
            db.add(Client(id=DEFAULT_CLIENT_ID, name="Demo Shop"))
            db.commit()


def init_telegram() -> TelegramNotifier | None:
    """Alerts are optional: without a token the app still detects and stores events."""
    if not (settings.telegram_bot_token and settings.telegram_chat_id):
        logging.warning("Telegram not configured: alerts disabled")
        return None
    notifier = TelegramNotifier(TelegramClient(settings.telegram_bot_token, settings.telegram_chat_id))
    notifier.start()
    manager.event_hooks.append(notifier.on_event)
    return notifier


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.notifier = init_telegram()
    yield
    manager.stop_all()  # stop camera threads cleanly on shutdown
    if app.state.notifier:
        app.state.notifier.stop()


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
