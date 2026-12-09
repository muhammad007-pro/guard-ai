"""Phase 1 CLI: run the motion-gated detector on a video file / webcam / stream and report FPS + RAM.

Examples (from the project root):
    python scripts/run_detector.py --source data/videos/people.mp4
    python scripts/run_detector.py --source 0                         # USB webcam
    python scripts/run_detector.py --source http://192.168.1.5:8080/video
    python scripts/run_detector.py --source data/videos/people.mp4 --all-frames   # max throughput
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.vision.detector import PersonDetector  # noqa: E402
from app.vision.draw import draw_overlay  # noqa: E402
from app.vision.motion import MotionGate  # noqa: E402
from app.vision.pipeline import FrameAnalyzer  # noqa: E402


def mb(nbytes: int) -> float:
    return nbytes / 1024 / 1024


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video path, webcam index (0) or http/rtsp URL")
    p.add_argument("--all-frames", action="store_true", help="analyze every frame (benchmark mode)")
    p.add_argument("--threads", type=int, default=0, help="onnxruntime threads, 0 = auto")
    p.add_argument("--save", help="optional path to save the annotated video")
    p.add_argument("--max-seconds", type=float, default=0, help="stop after N seconds (live sources)")
    args = p.parse_args()

    proc = psutil.Process()
    ram_start = mb(proc.memory_info().rss)

    detector = PersonDetector(settings.model_path, settings.img_size, settings.conf_threshold, threads=args.threads)
    ram_model = mb(proc.memory_info().rss)
    analyzer = FrameAnalyzer(detector, MotionGate(settings.motion_min_area_ratio))

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {args.source}")
    is_file = isinstance(source, str) and Path(source).exists()
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25

    # Files: pick every N-th frame to simulate ANALYZE_FPS. Live: throttle by wall clock.
    step = 1 if args.all_frames else max(1, round(src_fps / settings.analyze_fps))
    min_interval = 0 if args.all_frames else 1.0 / settings.analyze_fps

    writer = None
    frames_read = analyzed = motion_frames = yolo_calls = person_frames = 0
    yolo_ms_total = 0.0
    ram_peak = ram_model
    last_analysis = 0.0
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_read += 1
        now = time.perf_counter()
        if args.max_seconds and now - t_start > args.max_seconds:
            break
        if is_file and (frames_read - 1) % step:
            continue
        if not is_file and now - last_analysis < min_interval:
            continue
        last_analysis = now

        res = analyzer.analyze(frame)
        analyzed += 1
        motion_frames += res.motion
        if res.motion:
            yolo_calls += 1
            yolo_ms_total += res.yolo_ms
        person_frames += bool(res.detections)
        ram_peak = max(ram_peak, mb(proc.memory_info().rss))

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps / step, (w, h))
            writer.write(draw_overlay(frame, res.detections, analyzer.zone, res.in_zone))

    elapsed = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()

    print("\n=== Guard AI detector report ===")
    print(f"source              : {args.source} ({src_fps:.0f} fps source)")
    print(f"mode                : {'all frames' if args.all_frames else f'~{settings.analyze_fps} analyzed fps'}")
    print(f"frames read         : {frames_read}")
    print(f"frames analyzed     : {analyzed}")
    print(f"motion -> YOLO runs : {yolo_calls} ({100 * yolo_calls / max(1, analyzed):.0f}% of analyzed, "
          f"{100 - 100 * yolo_calls / max(1, analyzed):.0f}% skipped by motion gate)")
    print(f"frames with person  : {person_frames}")
    print(f"avg YOLO latency    : {yolo_ms_total / max(1, yolo_calls):.1f} ms")
    print(f"wall time           : {elapsed:.1f} s")
    print(f"analysis throughput : {analyzed / elapsed:.1f} frames/s")
    print(f"RAM (RSS)           : start {ram_start:.0f} MB, after model {ram_model:.0f} MB, peak {ram_peak:.0f} MB")


if __name__ == "__main__":
    main()
