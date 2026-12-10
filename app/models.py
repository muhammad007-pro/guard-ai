"""ORM models. Multi-tenant ready: every Camera and Event carries client_id.

Full product hierarchy is Platform -> Dealer -> Client -> Camera; the demo starts at Client.
"""
from datetime import datetime, time

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Time
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class Client(Base):
    __tablename__ = "clients"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    cameras: Mapped[list["Camera"]] = relationship(back_populates="client", cascade="all, delete-orphan")


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    source: Mapped[str] = mapped_column(String(500))  # file path, "0" for webcam, rtsp:// or http:// URL
    zone: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [[x, y], ...] normalized 0..1
    work_start: Mapped[time | None] = mapped_column(Time, nullable=True)  # outside work hours = "after hours"
    work_end: Mapped[time | None] = mapped_column(Time, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    client: Mapped[Client] = relationship(back_populates="cameras")
    events: Mapped[list["Event"]] = relationship(back_populates="camera", cascade="all, delete-orphan")


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"), index=True)
    type: Mapped[str] = mapped_column(String(30), index=True)  # see app.rules.EventType
    persons: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float)  # highest person confidence in the frame
    snapshot_path: Mapped[str | None] = mapped_column(String(300), nullable=True)  # relative to SNAPSHOT_DIR
    alert_status: Mapped[str] = mapped_column(String(10), default="none")  # none | sent | failed | dropped
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)  # VLM text, filled later
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)

    camera: Mapped[Camera] = relationship(back_populates="events")
