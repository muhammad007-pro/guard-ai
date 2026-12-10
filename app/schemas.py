"""Pydantic schemas: the API contract (input validation + output shape)."""
from datetime import datetime, time

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from app.rules import EventType

Point = tuple[float, float]


def _check_zone(zone: list[Point] | None) -> list[Point] | None:
    if zone is None:
        return None
    if len(zone) < 3:
        raise ValueError("zone needs at least 3 points")
    if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in zone):
        raise ValueError("zone points must be normalized to 0..1")
    return zone


class CameraBase(BaseModel):
    name: str = Field(min_length=1, max_length=100, examples=["Entrance"])
    source: str = Field(min_length=1, max_length=500, examples=["http://192.168.1.5:8080/video"])
    zone: list[Point] | None = Field(None, examples=[[[0.1, 0.5], [0.9, 0.5], [0.9, 1.0], [0.1, 1.0]]])
    work_start: time | None = Field(None, examples=["09:00"])
    work_end: time | None = Field(None, examples=["21:00"])

    _zone = field_validator("zone")(_check_zone)

    @model_validator(mode="after")
    def _hours_pair(self):
        if (self.work_start is None) != (self.work_end is None):
            raise ValueError("set both work_start and work_end, or neither")
        return self


class CameraCreate(CameraBase):
    pass


class CameraUpdate(BaseModel):
    """PATCH: every field optional; only sent fields are changed."""
    name: str | None = Field(None, min_length=1, max_length=100)
    source: str | None = Field(None, min_length=1, max_length=500)
    zone: list[Point] | None = None
    work_start: time | None = None
    work_end: time | None = None

    _zone = field_validator("zone")(_check_zone)


class CameraRead(CameraBase):
    model_config = ConfigDict(from_attributes=True)
    id: int
    client_id: int
    created_at: datetime
    running: bool = False


class CameraStatus(BaseModel):
    camera_id: int
    running: bool
    status: str
    error: str | None = None
    analysis_fps: float = 0.0
    events_created: int = 0


class EventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    client_id: int
    camera_id: int
    type: EventType
    persons: int
    confidence: float
    alert_status: str
    description: str | None = None
    created_at: datetime
    snapshot_path: str | None = Field(None, exclude=True)

    @computed_field
    @property
    def snapshot_url(self) -> str | None:
        return f"/api/events/{self.id}/snapshot" if self.snapshot_path else None
