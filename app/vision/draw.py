"""Drawing helpers for snapshots and the live stream."""
import cv2
import numpy as np

from app.vision.detector import Detection
from app.vision.zones import Zone, zone_to_pixels


def draw_overlay(frame: np.ndarray, detections: list[Detection], zone: Zone | None = None,
                 in_zone: list[bool] | None = None) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    if zone and len(zone) >= 3:
        cv2.polylines(out, [zone_to_pixels(zone, w, h)], True, (255, 200, 0), 2)
    for i, d in enumerate(detections):
        color = (0, 0, 255) if (in_zone is None or in_zone[i]) else (0, 200, 0)  # red = alert-worthy
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), color, 2)
        cv2.putText(out, f"person {d.conf:.2f}", (d.x1, max(15, d.y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
