"""Health check: is the app alive, is the DB reachable, how much RAM do we use."""
import psutil
from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.services.camera_manager import manager

router = APIRouter(tags=["system"])


@router.get("/health")
def health(request: Request, db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    alerts = getattr(request.app.state, "alerts", None)
    describer = alerts.describer if alerts else None
    return {
        "status": "ok" if db_ok else "degraded",
        "database": db_ok,
        "model_file": settings.model_path.exists(),
        "model_loaded": manager.model_loaded,
        "cameras_running": manager.running_count(),
        "ram_mb": round(psutil.Process().memory_info().rss / 1024 / 1024, 1),
        "telegram": bool(alerts and alerts.telegram),
        "vlm": describer.name if describer else None,  # e.g. "gemini:gemini-3.5-flash-lite"
        "vlm_described": alerts.described if alerts else 0,
        "vlm_failed": alerts.describe_failed if alerts else 0,
    }
