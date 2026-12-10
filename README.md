# 🛡️ Guard AI

<p align="center">
  <img src="docs/dashboard.png" alt="Guard AI dashboard: cameras and recent events with snapshots" width="76%">
  &nbsp;
  <img src="docs/telegram_alerts.png" alt="Telegram photo alerts sent by Guard AI" width="19%">
</p>

[![tests](https://github.com/muhammad007-pro/guard-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/muhammad007-pro/guard-ai/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Model: AGPL-3.0](https://img.shields.io/badge/YOLOv8%20weights-AGPL--3.0-orange.svg)](#license)

**AI video security for small businesses.** Guard AI connects to the cameras a shop or restaurant already has
(IP/RTSP, USB, even an Android phone), detects people with YOLOv8n **on an ordinary CPU**, and sends the owner a
**Telegram photo alert** when someone enters a restricted zone or appears after closing time.

This repository is a working MVP built to run on a **4 GB RAM laptop without a GPU**
(Intel Celeron N4120). Every design decision below was made for that constraint.

---

## Features

- **Any video source:** video file, USB webcam (`0`), RTSP or HTTP stream (Android "IP Webcam" app)
- **CPU-friendly pipeline:** OpenCV motion gate → YOLOv8n (ONNX Runtime, 320×320) only when something moves
- **Rules:** *person in zone* (polygon drawn in the browser) and *person after hours* (incl. overnight shifts)
- **Per-camera cooldown** so one intruder ≠ 100 messages
- **Telegram alerts** with an annotated snapshot, sent from a background queue with retries / rate-limit handling
- **VLM event descriptions (optional):** a Vision-Language Model (Google Gemini) adds a short factual sentence
  to each event, e.g. *"A person in a white shirt is standing near the door, holding a bag."*
- **REST API** (FastAPI, auto docs at `/docs`): camera CRUD, start/stop, event list/filter, snapshots, health
- **Dashboard** (Jinja2): live MJPEG stream with boxes, click-to-draw zone editor, event gallery
- **Multi-tenant-ready data model:** `Client → Camera → Event`, every query is scoped by `client_id`
- **44 pytest tests**, GitHub Actions CI (no model file, GPU or API key needed for tests)

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        A1[IP / RTSP camera]
        A2[USB webcam]
        A3[Android phone<br/>IP Webcam]
        A4[Video file]
    end

    subgraph Worker["Camera worker (1 thread per camera)"]
        B1[Read frames<br/>OpenCV] --> B2{Motion gate<br/>MOG2 ~2 ms}
        B2 -- no motion --> B1
        B2 -- motion --> B3[YOLOv8n person detector<br/>ONNX Runtime ~110 ms]
        B3 --> B4[Zone check<br/>feet point in polygon]
        B4 --> B5{Rules + cooldown}
    end

    Sources --> B1
    B5 -- event --> C1[(SQLite<br/>events)]
    B5 -- event --> C2[Snapshot .jpg]
    B5 -- hook --> D1[Alert queue<br/>1 background thread]
    D1 -- snapshot --> V1[VLM describer<br/>Gemini, optional]
    V1 -- description --> C1
    D1 --> D2[Telegram Bot API]

    subgraph API["FastAPI"]
        E1[REST /api/*]
        E2[MJPEG stream]
        E3[Dashboard<br/>Jinja2]
    end
    C1 --> E1
    B3 -. latest frame .-> E2
    E1 --> E3
    U[Owner browser] --> E3
    D2 --> P[Owner phone]
```

**Layers** (each can be replaced without touching the others):

| Layer | Folder | Demo | Production plan |
|---|---|---|---|
| Vision (pure logic, no I/O) | `app/vision/` | MOG2 + YOLOv8n ONNX | Bigger model / GPU / batching |
| Rules | `app/rules.py` | zone, after-hours, cooldown | Per-client rule engine |
| Services | `app/services/` | threads + in-process queue | Separate workers + Redis queue |
| Data | `app/db.py`, `app/models.py` | SQLite | PostgreSQL (change `DATABASE_URL`) + Alembic |
| API | `app/api/` | FastAPI | same + JWT auth per tenant |
| UI | `app/web/` | Jinja2 + fetch() to the JSON API | React (uses the same API) |

## Performance (measured on the target machine)

Intel Celeron N4120 @ 1.1 GHz, 4 cores, 3.8 GB RAM, no GPU, Windows 10, Python 3.12.
Sample: `people-detection.mp4` (768×432, 12 fps, 596 frames).

**PyTorch vs ONNX Runtime**: same 60 frames, YOLOv8n, imgsz=320, separate processes (`scripts/bench_backends.py`):

| Backend | Median latency | Throughput | RAM with model | Peak RAM |
|---|---|---|---|---|
| PyTorch (ultralytics) | 113 ms | 7.9 FPS | 302 MB | 419 MB |
| **ONNX Runtime** | **107 ms** | **8.4 FPS** | **150 MB** | **164 MB** |

Speed is about the same, but ONNX Runtime uses **~2.5× less RAM** and the app doesn't need the ~1 GB torch
install at all. On a machine with ~0.7 GB free RAM, that decided it: **torch is only used once, to export the model.**

**Full pipeline** (`scripts/run_detector.py`):

| Mode | Frames analyzed | YOLO runs | Skipped by motion gate | Peak RAM |
|---|---|---|---|---|
| 3 analyzed fps (default) | 149 | 62 | **58 %** | **129 MB** |
| Every frame (benchmark) | 596 | 259 | 57 % | 122 MB |

- At 3 analyzed fps the 50 s clip is processed in 11.8 s, **~4× faster than real time**: one camera uses about
  a quarter of this CPU.
- Whole server with 2 cameras running: **~180 MB RAM**, ~2.5 analyzed fps per camera.
- In a quiet shop at night the motion gate skips close to 100 % of YOLO calls.

## Quick start (Windows)

```powershell
git clone https://github.com/muhammad007-pro/guard-ai.git
cd guard-ai
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
copy .env.example .env          # then put your Telegram token / chat id into .env (optional)
```

**Get the model** (one time). The app needs `models/yolov8n_320.onnx`:

```powershell
py -3.12 -m venv .venv-export
.\.venv-export\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv-export\Scripts\python -m pip install -r requirements-export.txt
.\.venv-export\Scripts\python scripts\export_onnx.py
```

<details><summary>Low on RAM? Export in Google Colab instead</summary>

```python
!pip install -q ultralytics onnx
from ultralytics import YOLO
YOLO("yolov8n.pt").export(format="onnx", imgsz=320, opset=12, dynamic=False, simplify=False)
from google.colab import files; files.download("yolov8n.onnx")
```
Save the file as `models/yolov8n_320.onnx`.
</details>

**Run:**

```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --port 8000 --timeout-graceful-shutdown 3
```

- Dashboard: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs

**Try the detector alone** (prints FPS + RAM report):

```powershell
.\.venv\Scripts\python scripts\run_detector.py --source data\videos\people.mp4
.\.venv\Scripts\python scripts\run_detector.py --source 0 --max-seconds 20     # webcam
```

Sample video: [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) →
`people-detection.mp4`, saved to `data/videos/`.

**Tests:** `.\.venv\Scripts\python -m pytest`

## Telegram alerts

1. Message [@BotFather](https://t.me/BotFather) → `/newbot` → copy the token.
2. Send `/start` to your new bot, get your chat id from [@userinfobot](https://t.me/userinfobot).
3. Put both into `.env` (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`), then check: `python scripts\check_telegram.py`.

Without a token the app still detects and stores events; alerts are simply disabled.

## VLM event descriptions

When an event fires, the annotated snapshot can be sent to a **Vision-Language Model**. The model writes 1-2 short
factual sentences, which are saved in `Event.description`, added to the Telegram caption (📝) and shown on the
dashboard and events page. Real output from the benchmark (`VLM_LANGUAGE=uz`):

> *Bir kishi xonaning o'rtasida oq ko'ylak va kulrang bosh kiyimda turibdi.*
> ("A person in a white shirt and a grey head covering is standing in the middle of the room.")

**Enable it** in `.env` (get a key in [Google AI Studio](https://aistudio.google.com/)):

```env
VLM_ENABLED=true
GEMINI_API_KEY=...
VLM_MODEL=gemini-3.5-flash-lite
VLM_LANGUAGE=uz        # uz | en
```

**How it works**

```mermaid
flowchart LR
    E[Camera worker<br/>creates event] -- "enqueue (µs)" --> Q[Alert queue]
    Q --> W[Alert worker thread]
    W -- "snapshot, ≤640 px" --> V[VisionDescriber.describe]
    V -- "1-2 sentences or error" --> W
    W -- description --> DB[(Event.description)]
    W -- "caption + 📝" --> T[Telegram]
```

- **Interface + implementation:** `VisionDescriber` (abstract `describe(jpeg) -> str`) and `GeminiDescriber`
  (`app/services/describer.py`). OpenAI or a self-hosted model is one more class; nothing else changes.
- **Provider:** official [`google-genai`](https://pypi.org/project/google-genai/) SDK, `models.generate_content`,
  model `gemini-3.5-flash-lite`. Model choice was checked against the Gemini docs and the live model list for the
  key. Docs: *"For any new projects, use our latest models: Gemini 4 Hydrogen or 3.5 Flash-Lite"*. It is stable, free
  tier, and the fastest option.
- **Never slows the camera:** it runs in the existing alert thread. Camera workers only enqueue.
- **Bounded time:** the SDK HTTP timeout is 10 s (verified: a hanging server fails at 10.2 s with `ReadTimeout`),
  with one attempt only and no retries.
- **Graceful degradation:** if `VLM_ENABLED=false`, the key is missing, the SDK is absent, the API fails (seen in
  testing: `503 UNAVAILABLE`, server disconnects), or the timeout hits, then `description` stays empty and the
  Telegram alert is sent anyway. `/health` reports `vlm`, `vlm_described`, `vlm_failed`.
- **Prompt rules:** the model describes only people and their actions (position, movement, clothing, carried
  objects). It refers to each person neutrally (`a person` / `bir kishi`) and is told **not** to guess identity,
  name, age, gender, ethnicity, religion, health, emotions or intentions. Output is collapsed to plain text, capped
  at 300 characters, HTML-escaped on the dashboard and sent to Telegram without `parse_mode`.
- **The key never leaks:** it goes in a request header (not a URL), is hidden from `repr(settings)`, SDK HTTP loggers
  are muted, and error logs contain only the exception type and HTTP code. A check confirmed the key is in no log
  and no repo file.

**Measured on the 4 GB Celeron** (`scripts/bench_vlm.py`: real API, temp DB, no Telegram):

| Metric | Result |
|---|---|
| VLM latency, in the running pipeline (16 calls) | median **2.05 s**, mean 2.08 s, max 2.77 s, 0 failures |
| VLM latency, standalone (4 calls) | median 1.81 s (one cold-start call: 6.0 s) |
| Camera analyzed FPS, VLM **off** (2 runs × 60 s) | **2.52** fps (runs: 2.55, 2.48) |
| Camera analyzed FPS, VLM **on** (2 runs × 60 s, an event every ~5 s) | **2.58** fps (runs: 2.62, 2.55) |
| Process RAM, off → on | 188 → 190 MB |

The FPS difference (+2.6 %) is within the run-to-run spread (0.07 fps), so **VLM does not reduce camera FPS**.
Runs alternated off/on/on/off to cancel drift. An earlier single off/on pair showed −4.8 % (2.54 → 2.42),
which turned out to be noise. The cost of a description is about **2 s of extra alert latency**, because the
Telegram message waits for the description so it can go out as one message. It costs no detection throughput.

> VLM output is an assistive summary and can be wrong (e.g. clothing colors, "running" vs "walking").
> The snapshot is the evidence. The description is not.

## Privacy

- **Snapshots leave the machine only when VLM is enabled.** With `VLM_ENABLED=false` (the default), nothing is
  sent to any AI provider. Telegram alerts are a separate, also optional, channel.
- When enabled, each event snapshot (downscaled to ≤640 px) is sent to Google's Gemini API, a **third-party
  service**. On the **free tier**, Google's pricing page lists *"Used to improve our products: Yes"*. On the paid
  tier it is *"No"*. Don't send real customer footage through the free tier.
- The prompt forbids inferring identity or sensitive traits, but the image itself still shows people. Many
  jurisdictions require informing people about camera surveillance and about processing by third parties.
- **For production, a self-hosted VLM** (an open-weights vision-language model on the client's own server or GPU)
  is the privacy-preserving option: no footage leaves the premises. Thanks to the `VisionDescriber` interface it is
  a drop-in replacement.

## Use an Android phone as a camera

1. Install **IP Webcam** (Google Play) on the phone. Phone and PC must be on the **same Wi-Fi**.
2. In the app, set *Video resolution* to 640×480 (less CPU and traffic), then tap **Start server**.
3. The app shows an address like `http://192.168.1.5:8080`. Open it on the PC to check it works.
4. Dashboard → **Add camera** → source `http://192.168.1.5:8080/video` → **Start**.
5. Open **Live / zone**, click on the video to draw a zone, **Save**.

If the stream drops, the worker reconnects automatically every 5 s.

## API overview

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | DB, model, running cameras, RAM |
| GET / POST | `/api/cameras` | list / create |
| GET / PATCH / DELETE | `/api/cameras/{id}` | read / partial update (restarts a running worker) / delete |
| POST | `/api/cameras/{id}/start`, `/stop` | control processing |
| GET | `/api/cameras/{id}/status` | worker status, analyzed fps, error |
| GET | `/api/cameras/{id}/stream` | live MJPEG with boxes |
| GET | `/api/events?camera_id=&type=&since=&until=&limit=&offset=` | filter events |
| GET | `/api/events/{id}/snapshot` | annotated JPEG |

## Key design decisions

- **Motion gate before YOLO:** background subtraction costs ~2 ms, YOLO ~110 ms. Most of the time nothing moves.
- **ONNX Runtime instead of PyTorch at runtime:** same speed, 2.5× less RAM, smaller install (numbers above).
- **imgsz=320, ~3 analyzed fps:** enough to catch a walking person; 4× less compute than 640.
- **Zone check by the feet point** (bottom-center of the box), not the box center: someone standing *behind* a
  counter zone doesn't trigger it. Zones are stored normalized (0..1), so they work at any resolution.
- **Read every frame, analyze a few:** keeps RTSP buffers empty, so there is no growing delay.
- **One shared detector for all cameras:** one ONNX session in memory. Its `run()` is thread-safe.
- **Telegram through a bounded queue + sender thread:** a slow network never blocks video processing.
  Retries with backoff, honors `429 retry_after`, no retry on 4xx. `httpx` logging is lowered because Bot API
  URLs contain the token.
- **Tenant scoping in one dependency** (`get_current_client`): today it returns the demo client, tomorrow it
  reads a JWT. Another tenant's camera returns 404, not 403 (doesn't reveal it exists).

## Known limitations

- Someone standing perfectly still is absorbed into the background model and stops triggering the motion gate.
  Fix: a periodic "keep-alive" YOLO check every N seconds.
- Threads in one process: good for a few cameras (ONNX Runtime and OpenCV release the GIL), not for 50.
- No authentication on the dashboard: run it on `127.0.0.1` only.
- Tables are created with `create_all`. Schema changes need Alembic.
- The YOLOv8 weights are AGPL-3.0, not MIT. See [License](#license).

## Roadmap

1. **PostgreSQL + Alembic** migrations (only `DATABASE_URL` changes in code)
2. **Redis queue:** camera workers publish events; separate notifier/workers consume (horizontal scaling)
3. **React dashboard** on top of the existing JSON API, JWT auth
4. **Multi-GPU / batching:** a central inference service batching frames from many cameras
5. **Dealer channel:** `Platform → Dealer → Client → Camera` hierarchy, dealer panel, billing per camera
6. More rules: loitering time, line crossing, people counting; tracking (ByteTrack) to alert once per person
7. **Self-hosted VLM** behind the same `VisionDescriber` interface; send the photo alert first and edit the
   caption when the description arrives (zero added alert latency)

## Project structure

```
app/
  config.py            settings from .env (pydantic-settings)
  db.py, models.py     SQLAlchemy engine/session, Client → Camera → Event
  schemas.py           Pydantic API contract + validation
  rules.py             after-hours, zone rule, cooldown
  vision/              motion gate, ONNX detector, zones, drawing, pipeline
  services/            camera worker thread, camera manager, alert worker, Telegram client, VLM describer
  api/                 REST routers (cameras, events, health) + tenant dependency
  web/                 Jinja2 templates + CSS
scripts/               export_onnx, run_detector, bench_backends, bench_vlm, check_telegram
tests/                 pytest (44 tests)
docs/                  screenshots
```

## License

**Code: MIT.** All source code in this repository is released under the [MIT License](LICENSE).

**Model weights: AGPL-3.0. The MIT license does NOT cover them.**
The YOLOv8n weights (`yolov8n.pt` and the exported `yolov8n_320.onnx`) and the
[Ultralytics](https://github.com/ultralytics/ultralytics) library used to export them are licensed by
Ultralytics under **[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html)**.

- The weights are **not included** in this repository. `scripts/export_onnx.py` downloads them from Ultralytics
  on your machine.
- If you use the weights, their AGPL-3.0 terms apply to you, separately from this repository's MIT license.
- For a closed-source or commercial product, get an
  [Ultralytics Enterprise License](https://www.ultralytics.com/license) or replace the detector with a model under
  a permissive license. `app/vision/detector.py` only needs an ONNX model with the same output format, so the
  swap touches one file.

The screenshots and the sample video come from Intel's
[sample-videos](https://github.com/intel-iot-devkit/sample-videos) repository.
