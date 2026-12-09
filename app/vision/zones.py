"""Zone (ROI polygon) checks.

Zones are stored as normalized points [[x, y], ...] in 0..1, so the same zone works for any
camera resolution (phone stream 1280x720, webcam 640x480, ...).
"""
import cv2
import numpy as np

from app.vision.detector import Detection

Zone = list[list[float]]  # [[x, y], ...] normalized


def zone_to_pixels(zone: Zone, width: int, height: int) -> np.ndarray:
    return np.array([[x * width, y * height] for x, y in zone], dtype=np.int32)


def detection_in_zone(det: Detection, zone: Zone | None, width: int, height: int) -> bool:
    """A person is 'in the zone' if their feet (bottom-center of the box) are inside it.

    Feet, not box center: a person standing *behind* a counter zone should not trigger it.
    No zone (None or < 3 points) means the whole frame counts.
    """
    if not zone or len(zone) < 3:
        return True
    feet = (float((det.x1 + det.x2) / 2), float(det.y2))
    return cv2.pointPolygonTest(zone_to_pixels(zone, width, height), feet, False) >= 0
