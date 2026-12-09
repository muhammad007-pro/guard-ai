"""One-time: download YOLOv8n and export it to ONNX with a fixed 320x320 input.

Needs requirements-export.txt (ultralytics + torch). Run it from the project root:
    .venv-export\\Scripts\\python scripts\\export_onnx.py
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

MODELS = Path(__file__).resolve().parent.parent / "models"
IMG_SIZE = 320

MODELS.mkdir(exist_ok=True)
model = YOLO(str(MODELS / "yolov8n.pt"))  # downloads weights on first run
# Static shape (dynamic=False) lets onnxruntime optimize better; simplify=False avoids extra deps
onnx_path = model.export(format="onnx", imgsz=IMG_SIZE, opset=12, dynamic=False, simplify=False)
target = MODELS / f"yolov8n_{IMG_SIZE}.onnx"
shutil.move(onnx_path, target)
print(f"Saved: {target} ({target.stat().st_size / 1e6:.1f} MB)")
