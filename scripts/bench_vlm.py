"""Measure VLM latency and prove it doesn't reduce camera FPS.

Part 1: describe N snapshots sequentially -> latency stats.
Part 2: run a real camera worker on the sample video twice (VLM off / on) with a short cooldown,
        so many events fire, and compare analyzed FPS.

Uses a temporary DB/snapshot folder and never sends Telegram messages. Needs VLM_ENABLED + GEMINI_API_KEY.
    python scripts/bench_vlm.py [--seconds 60] [--samples 5]
"""
import argparse
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_tmp = Path(tempfile.mkdtemp(prefix="guard_ai_bench_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'bench.db').as_posix()}"
os.environ["SNAPSHOT_DIR"] = str(_tmp / "snapshots")
os.environ["ALERT_COOLDOWN_SEC"] = "5"  # many events -> stress the VLM path
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import psutil  # noqa: E402

from app.config import settings  # noqa: E402
from app.main import init_db  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.models import Camera, Event  # noqa: E402
from app.services.alerts import AlertWorker  # noqa: E402
from app.services.camera_worker import CameraConfig, CameraWorker  # noqa: E402
from app.services.describer import build_describer, load_jpeg  # noqa: E402
from app.vision.detector import PersonDetector  # noqa: E402
from app.vision.draw import draw_overlay  # noqa: E402

VIDEO = ROOT / "data" / "videos" / "people.mp4"


def stats(ms: list[float]) -> str:
    if not ms:
        return "no successful calls"
    return (f"n={len(ms)}  mean={statistics.mean(ms) / 1000:.2f}s  median={statistics.median(ms) / 1000:.2f}s  "
            f"min={min(ms) / 1000:.2f}s  max={max(ms) / 1000:.2f}s")


def sample_snapshots(detector, n: int) -> list[Path]:
    """Real-looking snapshots: frames where YOLO finds people, with boxes drawn (like event snapshots)."""
    cap, out = cv2.VideoCapture(str(VIDEO)), []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last_idx = -60
    for idx in range(0, total, 6):
        if len(out) >= n:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        dets = detector.detect(frame) if ok else []
        if dets and idx - last_idx >= 60:  # spread samples over the video
            path = _tmp / f"sample_{len(out)}.jpg"
            cv2.imwrite(str(path), draw_overlay(frame, dets))
            out.append(path)
            last_idx = idx
    return out


def part1_latency(describer, detector, n: int):
    print(f"\n=== Part 1: VLM latency ({describer.name}, language={settings.vlm_language}) ===")
    ms, failures = [], 0
    for path in sample_snapshots(detector, n):
        t0 = time.perf_counter()
        try:
            text = describer.describe(load_jpeg(path))
            ms.append((time.perf_counter() - t0) * 1000)
            print(f"  {ms[-1] / 1000:5.2f}s  {text}")
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {type(exc).__name__} {getattr(exc, 'code', '')}")
        time.sleep(1)  # stay polite with free-tier rate limits
    print(f"latency: {stats(ms)}  failures={failures}")


def part2_fps(describer, detector, seconds: float, rounds: int):
    # Alternating order (off,on,on,off,...) cancels drift such as CPU heat or background load
    order = [m for i in range(rounds) for m in (("off", "on") if i % 2 == 0 else ("on", "off"))]
    print(f"\n=== Part 2: camera FPS, VLM off vs on ({seconds:.0f}s per run, order {order}, cooldown 5s) ===")
    now = datetime.now()
    # Work hours that exclude "now" -> every person is an after_hours event
    start, end = (now + timedelta(hours=2)).time(), (now + timedelta(hours=3)).time()
    proc = psutil.Process()
    results = {"off": [], "on": []}
    latencies, examples = [], []
    for mode in order:
        with SessionLocal() as db:
            cam = Camera(client_id=1, name=f"bench-{mode}", source=str(VIDEO), work_start=start, work_end=end)
            db.add(cam)
            db.commit()
            cfg = CameraConfig(cam.id, 1, cam.name, cam.source, None, start, end)
        alerts = AlertWorker(telegram=None, describer=describer if mode == "on" else None)
        alerts.start()
        worker = CameraWorker(cfg, detector, on_event=alerts.on_event)
        worker.start()
        time.sleep(3)  # warm-up (open video, background model)
        f0, t0 = worker.frames_analyzed, time.perf_counter()
        peak_ram, cpu0 = 0.0, proc.cpu_times()
        while time.perf_counter() - t0 < seconds:
            time.sleep(1)
            peak_ram = max(peak_ram, proc.memory_info().rss / 1024 / 1024)
        fps = (worker.frames_analyzed - f0) / (time.perf_counter() - t0)
        cpu1 = proc.cpu_times()
        worker.stop()
        worker.join(5)
        alerts.stop(timeout=15)  # let queued descriptions finish
        with SessionLocal() as db:
            evs = db.query(Event).filter_by(camera_id=cfg.id).all()
        cpu_pct = 100 * ((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / seconds / psutil.cpu_count()
        results[mode].append(fps)
        latencies += alerts.vlm_latencies_ms
        examples += [e.description for e in evs if e.description]
        print(f"VLM {mode:3}: analyzed fps={fps:.2f}  events={len(evs)}  "
              f"described={sum(1 for e in evs if e.description)}  vlm_failed={alerts.describe_failed}  "
              f"peak RAM={peak_ram:.0f} MB  process CPU={cpu_pct:.0f}%")

    off, on = statistics.mean(results["off"]), statistics.mean(results["on"])
    spread = max(results["off"]) - min(results["off"])
    print(f"\nmean analyzed fps: off={off:.2f}  on={on:.2f}  change={100 * (on - off) / off:+.1f}%  "
          f"(run-to-run spread with VLM off: {spread:.2f} fps; target {settings.analyze_fps} fps)")
    print(f"in-pipeline VLM latency: {stats(latencies)}")
    print("example descriptions from real events:")
    for text in examples[:3]:
        print(f"  - {text}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--rounds", type=int, default=2, help="each round = one off run + one on run")
    args = p.parse_args()

    describer = build_describer(settings)
    if describer is None:
        sys.exit("VLM is off: set VLM_ENABLED=true and GEMINI_API_KEY in .env")
    init_db()
    detector = PersonDetector(settings.model_path, settings.img_size, settings.conf_threshold)
    part1_latency(describer, detector, args.samples)
    part2_fps(describer, detector, args.seconds, args.rounds)


if __name__ == "__main__":
    main()
