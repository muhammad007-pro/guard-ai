"""Event rules and alert cooldown. Pure functions/classes: easy to unit-test."""
import time as _time
from datetime import time
from enum import Enum
from typing import Callable, Hashable

from app.vision.pipeline import FrameResult


class EventType(str, Enum):
    PERSON_IN_ZONE = "person_in_zone"
    AFTER_HOURS = "after_hours"


def is_after_hours(now: time, work_start: time | None, work_end: time | None) -> bool:
    """True if `now` is outside working hours. No hours configured = rule disabled."""
    if work_start is None or work_end is None:
        return False
    if work_start <= work_end:                       # e.g. 09:00-21:00
        return not (work_start <= now < work_end)
    return not (now >= work_start or now < work_end)  # overnight shift, e.g. 18:00-02:00


def evaluate(result: FrameResult, has_zone: bool, now: time,
             work_start: time | None, work_end: time | None) -> EventType | None:
    """Decide which event (if any) this frame produces.

    - After hours: any person (inside the zone, if a zone is set) -> AFTER_HOURS (most severe).
    - Working hours: only a person inside a configured zone -> PERSON_IN_ZONE.
      Without a zone, people during working hours are normal customers -> no event.
    """
    if not result.person_in_zone:  # with no zone every detection counts as "in zone"
        return None
    if is_after_hours(now, work_start, work_end):
        return EventType.AFTER_HOURS
    if has_zone:
        return EventType.PERSON_IN_ZONE
    return None


class Cooldown:
    """Allow at most one event per key every `seconds` (key = event type per camera)."""

    def __init__(self, seconds: float, clock: Callable[[], float] = _time.monotonic):
        self.seconds = seconds
        self.clock = clock  # injectable so tests don't need to sleep
        self._last: dict[Hashable, float] = {}

    def allow(self, key: Hashable) -> bool:
        now = self.clock()
        last = self._last.get(key)
        if last is not None and now - last < self.seconds:
            return False
        self._last[key] = now
        return True
