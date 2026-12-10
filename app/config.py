"""Central configuration, loaded from environment variables / .env file."""
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # Database: swap to a PostgreSQL URL later without touching code
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'guard_ai.db').as_posix()}"

    # Telegram (empty = alerts disabled, app still works)
    telegram_bot_token: str = Field("", repr=False)
    telegram_chat_id: str = ""

    # Detector
    model_path: Path = BASE_DIR / "models" / "yolov8n_320.onnx"
    img_size: int = 320
    analyze_fps: float = 3.0
    conf_threshold: float = 0.4
    motion_min_area_ratio: float = 0.005  # min moving area as share of the frame

    # Events
    alert_cooldown_sec: int = 60
    snapshot_dir: Path = BASE_DIR / "data" / "snapshots"

    # VLM event descriptions (optional; off unless enabled AND a key is set)
    vlm_enabled: bool = False
    gemini_api_key: str = Field("", repr=False)  # repr=False: never shown if settings are printed
    vlm_model: str = "gemini-3.5-flash-lite"
    vlm_language: Literal["uz", "en"] = "en"
    vlm_timeout_sec: float = 10.0


settings = Settings()
