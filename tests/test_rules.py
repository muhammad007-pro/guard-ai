from datetime import time

from app.rules import Cooldown, EventType, evaluate, is_after_hours
from app.vision.detector import Detection
from app.vision.pipeline import FrameResult

PERSON = Detection(0, 0, 10, 10, 0.9)


def result(in_zone: bool) -> FrameResult:
    return FrameResult(motion=True, detections=[PERSON], in_zone=[in_zone])


# ---- after hours ----
def test_after_hours_day_shift():
    assert not is_after_hours(time(12, 0), time(9, 0), time(21, 0))
    assert is_after_hours(time(22, 0), time(9, 0), time(21, 0))
    assert is_after_hours(time(8, 59), time(9, 0), time(21, 0))
    assert is_after_hours(time(21, 0), time(9, 0), time(21, 0))  # end is exclusive


def test_after_hours_overnight_shift():
    # Bar open 18:00-02:00
    assert not is_after_hours(time(23, 0), time(18, 0), time(2, 0))
    assert not is_after_hours(time(1, 0), time(18, 0), time(2, 0))
    assert is_after_hours(time(10, 0), time(18, 0), time(2, 0))


def test_after_hours_disabled_without_hours():
    assert not is_after_hours(time(3, 0), None, None)


# ---- rule evaluation ----
def test_person_in_zone_during_work_hours():
    assert evaluate(result(True), True, time(12, 0), time(9, 0), time(21, 0)) == EventType.PERSON_IN_ZONE


def test_after_hours_wins_over_zone():
    assert evaluate(result(True), True, time(23, 0), time(9, 0), time(21, 0)) == EventType.AFTER_HOURS


def test_customers_without_zone_are_normal():
    assert evaluate(result(True), False, time(12, 0), time(9, 0), time(21, 0)) is None


def test_person_outside_zone_no_event():
    assert evaluate(result(False), True, time(23, 0), time(9, 0), time(21, 0)) is None


def test_no_person_no_event():
    assert evaluate(FrameResult(motion=True), False, time(23, 0), time(9, 0), time(21, 0)) is None


# ---- cooldown ----
class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_cooldown_blocks_repeats_then_allows():
    clock = FakeClock()
    cd = Cooldown(60, clock=clock)
    assert cd.allow("after_hours")
    clock.t += 30
    assert not cd.allow("after_hours")
    clock.t += 31
    assert cd.allow("after_hours")


def test_cooldown_keys_are_independent():
    cd = Cooldown(60, clock=FakeClock())
    assert cd.allow("after_hours")
    assert cd.allow("person_in_zone")
