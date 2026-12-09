"""Frame analyzer: motion gate -> YOLO (only on motion) -> zone check.

Pure logic, no I/O: the same class is used by the CLI benchmark and (later) the camera worker.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from app.vision.detector import Detection, PersonDetector
from app.vision.motion import MotionGate
from app.vision.zones import Zone, detection_in_zone


@dataclass
class FrameResult:
    motion: bool
    detections: list[Detection] = field(default_factory=list)
    in_zone: list[bool] = field(default_factory=list)
    yolo_ms: float = 0.0  # 0 when YOLO was skipped

    @property
    def person_in_zone(self) -> bool:
        return any(self.in_zone)


class FrameAnalyzer:
    def __init__(self, detector: PersonDetector, motion_gate: MotionGate, zone: Zone | None = None):
        self.detector = detector
        self.motion_gate = motion_gate
        self.zone = zone

    def analyze(self, frame: np.ndarray) -> FrameResult:
        if not self.motion_gate.check(frame):
            return FrameResult(motion=False)

        t0 = time.perf_counter()
        detections = self.detector.detect(frame)
        yolo_ms = (time.perf_counter() - t0) * 1000

        h, w = frame.shape[:2]
        in_zone = [detection_in_zone(d, self.zone, w, h) for d in detections]
        return FrameResult(motion=True, detections=detections, in_zone=in_zone, yolo_ms=yolo_ms)
