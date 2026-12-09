"""YOLOv8n person detector running on onnxruntime (CPU, no torch needed)."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PERSON_CLASS_ID = 0  # COCO class 0 = person


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float


class PersonDetector:
    def __init__(self, model_path: Path, img_size: int = 320, conf_threshold: float = 0.4,
                 iou_threshold: float = 0.45, threads: int = 0):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run scripts/export_onnx.py first.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 = let onnxruntime decide
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def _letterbox(self, frame: np.ndarray):
        """Resize keeping aspect ratio and pad to a square img_size x img_size."""
        h, w = frame.shape[:2]
        scale = self.img_size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_top, pad_left = (self.img_size - nh) // 2, (self.img_size - nw) // 2
        canvas = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
        canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = resized
        return canvas, scale, pad_left, pad_top

    def detect(self, frame: np.ndarray) -> list[Detection]:
        img, scale, pad_x, pad_y = self._letterbox(frame)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        # Output shape (1, 84, N): 4 box values (cx, cy, w, h) + 80 class scores per candidate
        preds = self.session.run(None, {self.input_name: blob})[0][0].T
        scores = preds[:, 4 + PERSON_CLASS_ID]
        keep = scores > self.conf_threshold
        if not keep.any():
            return []
        boxes, scores = preds[keep, :4], scores[keep]

        # cx,cy,w,h (letterboxed) -> x,y,w,h in original frame coordinates
        xywh = np.empty_like(boxes)
        xywh[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - pad_x) / scale
        xywh[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - pad_y) / scale
        xywh[:, 2] = boxes[:, 2] / scale
        xywh[:, 3] = boxes[:, 3] / scale

        # Non-maximum suppression removes overlapping boxes of the same person
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf_threshold, self.iou_threshold)
        h, w = frame.shape[:2]
        result = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = xywh[i]
            result.append(Detection(
                x1=max(0, int(x)), y1=max(0, int(y)),
                x2=min(w - 1, int(x + bw)), y2=min(h - 1, int(y + bh)),
                conf=float(scores[i]),
            ))
        return result
