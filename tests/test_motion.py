import numpy as np

from app.vision.motion import MotionGate


def frame_with_box(x: int) -> np.ndarray:
    f = np.full((240, 320, 3), 80, dtype=np.uint8)
    f[100:160, x:x + 40] = 255  # bright "object"
    return f


def test_no_motion_on_static_scene():
    gate = MotionGate(min_area_ratio=0.005, warmup_frames=3)
    static = frame_with_box(20)
    results = [gate.check(static) for _ in range(20)]
    assert not any(results)


def test_detects_moving_object():
    gate = MotionGate(min_area_ratio=0.005, warmup_frames=3)
    for _ in range(10):  # learn the background
        gate.check(frame_with_box(20))
    assert gate.check(frame_with_box(200))  # object jumped -> motion
    assert gate.last_ratio > 0.005


def test_warmup_never_reports_motion():
    gate = MotionGate(warmup_frames=5)
    assert not any(gate.check(frame_with_box(x)) for x in range(0, 250, 50))  # 5 very different frames
