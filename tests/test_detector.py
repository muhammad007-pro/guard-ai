"""Detector post-processing tested with a fake ONNX session (no model file needed)."""
import numpy as np

from app.vision.detector import PersonDetector


class FakeSession:
    def __init__(self, preds: np.ndarray):
        self.preds = preds

    def run(self, _outputs, _inputs):
        return [self.preds]


def make_detector(candidates: list[tuple[float, float, float, float, float, int]]) -> PersonDetector:
    """candidates: (cx, cy, w, h, score, class_id) in 320x320 letterboxed coordinates."""
    preds = np.zeros((1, 84, len(candidates)), dtype=np.float32)
    for i, (cx, cy, w, h, score, cls) in enumerate(candidates):
        preds[0, :4, i] = [cx, cy, w, h]
        preds[0, 4 + cls, i] = score
    det = PersonDetector.__new__(PersonDetector)  # skip __init__ (no model file)
    det.session, det.input_name = FakeSession(preds), "images"
    det.img_size, det.conf_threshold, det.iou_threshold = 320, 0.4, 0.45
    return det


def test_box_is_mapped_back_to_original_frame():
    # 640x320 frame -> scale 0.5, letterboxed to 320x160 with 80 px padding on top
    det = make_detector([(160, 160, 50, 100, 0.9, 0)])
    [d] = det.detect(np.zeros((320, 640, 3), dtype=np.uint8))
    # center (160,160) -> unpad y: 80 -> unscale x2: (320, 160); size (100, 200)
    assert (d.x1, d.y1, d.x2, d.y2) == (270, 60, 370, 260)
    assert abs(d.conf - 0.9) < 1e-6


def test_only_persons_above_threshold():
    det = make_detector([(100, 100, 40, 80, 0.9, 2),    # car
                         (200, 200, 40, 80, 0.2, 0)])   # low-confidence person
    assert det.detect(np.zeros((320, 320, 3), dtype=np.uint8)) == []


def test_nms_merges_duplicates():
    det = make_detector([(100, 100, 40, 80, 0.9, 0), (102, 101, 40, 80, 0.8, 0), (250, 200, 40, 80, 0.7, 0)])
    assert len(det.detect(np.zeros((320, 320, 3), dtype=np.uint8))) == 2
