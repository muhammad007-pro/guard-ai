"""Motion gate: cheap OpenCV background subtraction that decides if YOLO should run.

Running YOLO on every frame wastes CPU when nothing moves (most of the night in a shop).
Background subtraction costs ~1-2 ms per frame, YOLO costs ~100 ms on a weak CPU.
"""
import cv2
import numpy as np


class MotionGate:
    def __init__(self, min_area_ratio: float = 0.005, warmup_frames: int = 5, proc_width: int = 320):
        self.min_area_ratio = min_area_ratio  # share of frame pixels that must change
        self.warmup_frames = warmup_frames    # background model needs a few frames to settle
        self.proc_width = proc_width          # work on a small copy: faster, less noise
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.frames_seen = 0
        self.last_ratio = 0.0

    def check(self, frame: np.ndarray) -> bool:
        """Return True if the frame contains enough motion."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.proc_width, int(h * self.proc_width / w)))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        mask = self.subtractor.apply(gray)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)  # remove pixel noise

        self.frames_seen += 1
        self.last_ratio = cv2.countNonZero(mask) / mask.size
        if self.frames_seen <= self.warmup_frames:
            return False
        return self.last_ratio >= self.min_area_ratio
