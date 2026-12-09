"""Compare YOLOv8n inference cost: PyTorch (ultralytics) vs onnxruntime, same frames, imgsz=320.

    .venv-export\\Scripts\\python scripts\\bench_backends.py --backend torch
    .venv\\Scripts\\python        scripts\\bench_backends.py --backend onnx
Run each backend in a separate process so RAM numbers don't mix.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def mb() -> float:
    return psutil.Process().memory_info().rss / 1024 / 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["torch", "onnx"], required=True)
    p.add_argument("--video", default=str(ROOT / "data/videos/people.mp4"))
    p.add_argument("--n", type=int, default=60, help="frames to time")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    frames = [cap.read()[1] for _ in range(args.n + 5)]
    ram0 = mb()

    if args.backend == "torch":
        from ultralytics import YOLO
        model = YOLO(str(ROOT / "models/yolov8n.pt"))
        def infer(f): return model.predict(f, imgsz=320, classes=[0], verbose=False, device="cpu")
    else:
        from app.vision.detector import PersonDetector
        det = PersonDetector(ROOT / "models/yolov8n_320.onnx", 320)
        infer = det.detect

    ram_loaded = mb()
    for f in frames[:5]:  # warm-up (first calls are slower)
        infer(f)

    times, peak = [], ram_loaded
    for f in frames[5:]:
        t0 = time.perf_counter()
        infer(f)
        times.append((time.perf_counter() - t0) * 1000)
        peak = max(peak, mb())

    print(f"backend={args.backend}  frames={len(times)}  "
          f"median={statistics.median(times):.1f} ms  mean={statistics.mean(times):.1f} ms  "
          f"-> {1000 / statistics.mean(times):.1f} FPS  |  "
          f"RAM: base {ram0:.0f} MB, +model {ram_loaded:.0f} MB, peak {peak:.0f} MB")


if __name__ == "__main__":
    main()
