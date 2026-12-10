"""VLM event descriptions: turn a snapshot into 1-2 short factual sentences.

`VisionDescriber` is the interface; `GeminiDescriber` is one implementation. Adding OpenAI or a local model
(e.g. a self-hosted VLM) = one new class, nothing else changes.
"""
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path

import cv2

log = logging.getLogger(__name__)

MAX_IMAGE_SIDE = 640  # smaller upload = lower latency and cost; enough detail for a short description
MAX_CHARS = 300

LANGUAGES = {"en": "English", "uz": "Uzbek (Latin script)"}
# Neutral way to refer to people, per language (an English word inside the prompt leaked into Uzbek answers)
NEUTRAL_TERMS = {"en": "'a person'", "uz": "'bir kishi' or 'shaxs'"}


def build_prompt(language: str) -> str:
    return (
        "You describe snapshots from a shop security camera. People detected by the system are marked "
        "with red boxes.\n"
        "Write 1-2 short factual sentences about the people only: where they are and what they are doing "
        "(e.g. walking, standing near the door, holding a bag, clothing colors).\n"
        f"Refer to each person neutrally as {NEUTRAL_TERMS.get(language, NEUTRAL_TERMS['en'])}. "
        "Do NOT guess or mention identity, name, age, gender, ethnicity, "
        "religion, health, emotions or intentions. Do not describe the room unless needed for position.\n"
        "If no person is clearly visible, say only that no person is clearly visible.\n"
        f"Answer in {LANGUAGES.get(language, 'English')}. Plain text, no markdown, no quotes."
    )


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip().strip('"\'“”')
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS - 1].rstrip() + "…"


def load_jpeg(path: Path, max_side: int = MAX_IMAGE_SIDE) -> bytes:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image {path}")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("jpeg encode failed")
    return buf.tobytes()


class VisionDescriber(ABC):
    name: str = "base"

    @abstractmethod
    def describe(self, jpeg: bytes) -> str:
        """Return a short description. Raise on any failure: the caller decides how to degrade."""


class GeminiDescriber(VisionDescriber):
    """Google Gemini via the official `google-genai` SDK (models.generate_content)."""

    def __init__(self, api_key: str, model: str, language: str = "en", timeout_sec: float = 10.0, client=None):
        from google import genai  # lazy import: the SDK is only loaded when VLM is enabled
        from google.genai import types

        self.types = types
        self.model = model
        self.name = f"gemini:{model}"
        self.prompt = build_prompt(language)
        # One attempt only: no retries (a 4xx won't fix itself; a late description is worth little).
        # The key goes in a request header, never into a URL or our logs.
        self.client = client or genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=int(timeout_sec * 1000),  # SDK timeout is in milliseconds
            retry_options=types.HttpRetryOptions(attempts=1),
        ))

    def describe(self, jpeg: bytes) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=[self.types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), self.prompt],
            config=self.types.GenerateContentConfig(max_output_tokens=200, temperature=0.2),
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("empty VLM response")
        return clean_text(text)


def build_describer(settings) -> VisionDescriber | None:
    """Factory used at startup. Returns None (feature off) instead of failing the app."""
    if not settings.vlm_enabled:
        return None
    if not settings.gemini_api_key:
        log.warning("VLM_ENABLED=true but GEMINI_API_KEY is empty: descriptions disabled")
        return None
    try:
        return GeminiDescriber(settings.gemini_api_key, settings.vlm_model, settings.vlm_language,
                               settings.vlm_timeout_sec)
    except Exception as exc:  # e.g. SDK not installed
        log.warning("VLM init failed (%s): descriptions disabled", type(exc).__name__)
        return None
