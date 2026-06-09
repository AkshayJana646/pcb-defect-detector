# PCB Defect Detector

An end-to-end computer vision system that detects manufacturing defects on
printed circuit boards. Upload a PCB image and get back an annotated image
with bounding boxes around each defect, a per-class breakdown, confidence
scores, and inference timing — powered by a fine-tuned YOLOv8 model served
through a FastAPI backend with a web frontend.

## Detected defect classes

- `missing_hole` — a drilled hole that should be present but isn't
- `mouse_bite` — an irregular notch eaten out of a copper edge
- `open_circuit` — a broken/interrupted copper trace
- `short` — an unintended copper bridge between traces
- `spur` — an unwanted spike of copper jutting off a trace
- `spurious_copper` — stray copper left where it shouldn't be

## Features

- **Single & batch detection** — process one image or many in a request
- **Web UI** — drag-and-drop upload, adjustable confidence threshold,
  annotated-image preview, color-coded defect breakdown
- **Detection history & analytics** — every run is logged to SQLite, with
  `/history` and `/stats` endpoints for trend analysis
- **ONNX export** — ~5x faster CPU inference vs. PyTorch (≈8ms vs. ≈40ms
  per image), for fast, portable deployment
- **Dockerized** — runs anywhere with `docker compose up`, no manual venv
  setup required

## Architecture

```
┌──────────────┐   HTTP/JSON    ┌──────────────┐   in-process   ┌──────────────┐
│   Browser    │ ─────────────▶ │   FastAPI    │ ─────────────▶ │   YOLOv8     │
│ (HTML/CSS/JS)│ ◀───────────── │   backend    │ ◀───────────── │   model      │
└──────────────┘                └──────┬───────┘                └──────────────┘
  localhost:5500                       │ logs every run
  (dev only, Live Server)              ▼
                                ┌──────────────┐
                                │   SQLite     │
                                │ detections.db│
                                └──────────────┘
```

**Request flow**: the browser builds a `FormData` payload (image +
confidence) and sends it via `fetch()` to `POST /detect` → FastAPI decodes
the image (Pillow → NumPy → OpenCV) → YOLOv8 runs inference → OpenCV draws
the bounding boxes and the result is JPEG + base64 encoded → the detection
summary is logged to SQLite → JSON is returned and rendered in the browser.

## Model

- **Base**: YOLOv8 nano, pretrained on COCO, fine-tuned (transfer learning)
  on the PCB defect dataset — starting from general visual features instead
  of training from scratch, which is far more data-efficient
- **Training**: 100 epochs (early stopping, patience 20), 640×640 images,
  batch size 16, AdamW optimizer, lr0 = 0.001, trained on GPU
- **Why "nano"?** Smallest/fastest YOLOv8 variant — appropriate for a
  visually-distinct defect domain and a near-real-time inspection workflow

| Metric | Score |
|---|---|
| mAP@50 | 98.8% |
| mAP@50-95 | 57.7% |
| Precision | 97.9% |
| Recall | 98.4% |
| Inference (GPU) | ~2 ms/image |
| Inference (CPU, ONNX) | ~8-9 ms/image |

> The gap between mAP@50 and mAP@50-95 is expected for small objects like
> PCB defects: the model reliably *finds* defects (high mAP@50) but its
> bounding boxes aren't pixel-perfect (lower mAP@50-95). Closing that gap
> would mean more annotated data, higher input resolution, or a larger
> model variant — all at the cost of inference speed.

## Tech stack — what's used and why

**Machine learning**
- **PyTorch** — runs the neural network; trains and serves the model
- **Ultralytics YOLOv8** — single-pass object detection (classifies *and*
  localizes in one forward pass — fast enough for near-real-time inspection)
- **OpenCV** — color conversion, drawing bounding boxes, JPEG encoding
- **NumPy / Pillow** — image loading and array representation
- **Matplotlib** — training-time charts (loss curves, confusion matrix)

**Backend / API**
- **FastAPI** — async, type-hint-driven web framework; defines the routes,
  validates requests, returns JSON, generates OpenAPI docs automatically
- **Uvicorn** — the ASGI server process that actually listens on the port
- **CORS middleware** — explicitly allows the frontend's origin
  (`localhost:5500`) to call the API (`localhost:8001`); browsers block
  cross-origin requests by default
- **python-multipart / Pydantic** — file-upload parsing and request validation

**Data**
- **SQLite** — file-based database logging every detection run; normalized
  into `detection_runs` (one row per processed image) and `detection_items`
  (one row per defect class found), linked by a foreign key. Chosen because
  this is a single-instance deployment with no need for a separate DB server

**Model optimization**
- **ONNX / ONNX Runtime** — exports the trained model to a portable static
  graph format and runs it through a runtime that applies graph-level
  optimizations (operator fusion, kernel tuning) that training frameworks
  skip — roughly a 5x CPU speedup, with verified-identical detection output

**Frontend**
- **HTML / CSS / JavaScript** — drag-and-drop upload, live preview, dark
  theme, `fetch()` with an `AbortController` timeout, dynamic results
  rendering color-coded by confidence
- **Live Server** — local dev tool that serves the static frontend with
  auto-reload (not part of the shipped product)

**Infrastructure**
- **venv** — isolates Python dependencies
- **Docker / Docker Compose** — packages the app, dependencies, and system
  libraries (OpenCV needs `libgl1`/`libglib2.0-0` even headless) into one
  reproducible image; uses CPU-only PyTorch wheels and the ONNX model by
  default to keep the image small and fast; a named volume persists the
  SQLite database across rebuilds

## Project structure

```
pcb-defect-detector/
├── app/                    # FastAPI backend + frontend static files
│   ├── main.py             # Routes, model loading, inference logic
│   ├── db.py               # SQLite schema + logging/query helpers
│   └── static/             # index.html, css/, js/
├── src/                    # Training & tooling scripts
│   ├── train.py            # Fine-tunes YOLOv8 on the PCB dataset
│   ├── export_onnx.py      # Exports best.pt -> best.onnx
│   └── check_dataset.py    # Dataset validation utility
├── models/                 # Base/pretrained YOLO weights
├── runs/pcb_v1-3/          # Final training run (weights, metrics, plots)
├── dataset/                # Training/validation images + labels + data.yaml
├── demo/examples/          # Sample PCB images for quick testing
├── test_api.py             # CLI test for /detect
├── test_batch_and_history.py  # CLI test for batch/history/stats endpoints
├── Dockerfile / docker-compose.yml / .dockerignore
└── requirement.txt
```

## Getting started

### 1. Set up the environment

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirement.txt
```

### 2. Run the backend

```cmd
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

Use the faster ONNX inference path:

```cmd
set MODEL_FORMAT=onnx
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### 3. Open the frontend

Serve `app/static/index.html` with VS Code's Live Server extension
(`http://localhost:5500`), drop in a PCB image, and click **Detect Defects**.

### 4. Or run it with Docker

```cmd
docker compose up --build
```

This builds a CPU-only image with the ONNX model enabled by default and
exposes the API on port 8001, with detection history persisted in a named
volume (`DB_PATH=/app/data/detections.db`).

## API reference

| Endpoint | Description |
|---|---|
| `GET /` | Health check |
| `POST /detect` | Run detection on a single image (`file`, query param `confidence`, default 0.4) |
| `POST /detect/batch` | Run detection on multiple images (`files`, query param `confidence`) |
| `GET /history?limit=N` | Most recent logged detection runs (default limit 50) |
| `GET /stats` | Aggregate analytics (totals, averages, defects grouped by class) |

Example response from `POST /detect`:

```json
{
  "success": true,
  "inference_ms": 8.4,
  "total_defects": 2,
  "detections": [
    {"class": "missing_hole", "count": 2, "avg_confidence": 0.778}
  ],
  "annotated_image": "<base64-encoded JPEG with bounding boxes drawn>"
}
```

## Testing

With the backend running:

```cmd
python test_api.py
python test_batch_and_history.py
```

`test_api.py` exercises `/detect` against a sample image and prints success
status, defect counts, inference time, and per-class results.
`test_batch_and_history.py` exercises `/detect/batch`, `/history`, and
`/stats` end-to-end.

## Training your own model

```cmd
python src/train.py
```

Fine-tunes a COCO-pretrained YOLOv8 nano model (`models/yolov8n.pt`) on
`dataset/`, writing a new run folder under `runs/`. Export the result to
ONNX with:

```cmd
python src/export_onnx.py
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Frontend hangs on a loading spinner forever, no server logs | A full-page loading overlay intercepts every click before any JS runs | Already fixed in this codebase — overlay visibility is controlled via `style.display`, not the `hidden` attribute |
| "Could not connect to the API" | Backend isn't running on port 8001, or the frontend's origin isn't in the CORS allow-list | Start the backend; confirm Live Server's port matches `app/main.py`'s CORS config |
| Detection feels slow | Running the PyTorch (`.pt`) backend on CPU | Set `MODEL_FORMAT=onnx` for ~5x faster CPU inference |

## Possible improvements

- Higher input resolution / more annotated data to close the mAP@50-95 gap
- A dedicated model-serving layer (Triton/TorchServe) for high-throughput,
  multi-instance deployments
- Swap SQLite for Postgres if concurrent writes from multiple instances
  become necessary
- Authentication/rate-limiting if exposed beyond a local network
