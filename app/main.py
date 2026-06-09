from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import time
import io
import os
from typing import List
from PIL import Image

from . import db

# ── Load model once at startup ───────────────────────────────
# Set MODEL_FORMAT=onnx to use the exported ONNX weights (faster on CPU).
WEIGHTS_DIR = "runs/pcb_v1-3/weights"
MODEL_FORMAT = os.getenv("MODEL_FORMAT", "pt")
WEIGHTS_PATH = f"{WEIGHTS_DIR}/best.{'onnx' if MODEL_FORMAT == 'onnx' else 'pt'}"

print(f"Loading model ({WEIGHTS_PATH})...")
model = YOLO(WEIGHTS_PATH)
print("Model loaded and ready")

# ── Initialize detection history database ────────────────────
db.init_db()

ALLOWED_TYPES = ["image/jpeg", "image/png", "image/jpg", "image/bmp"]

# ── Create FastAPI app ───────────────────────────────────────
app = FastAPI(title="PCB Defect Detector API")

# ── Allow frontend to talk to backend ───────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ── Serve frontend files ─────────────────────────────────────
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# ── Health check endpoint ────────────────────────────────────
@app.get("/")
def root():
    return {"status": "PCB Defect Detector API is running"}

# ── Shared inference helper ───────────────────────────────────
def run_detection(contents: bytes, confidence: float):
    """Run YOLO inference on raw image bytes. Returns a result dict.

    Raises ValueError for empty/unreadable images so callers can map
    that to the appropriate HTTP status.
    """
    if len(contents) == 0:
        raise ValueError("Uploaded file is empty.")

    # Convert to numpy array for OpenCV
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # Run inference and time it
    start = time.time()
    results = model.predict(image_bgr, conf=confidence, verbose=False)
    inference_ms = round((time.time() - start) * 1000, 1)

    # Draw bounding boxes on image
    annotated = results[0].plot()

    # Encode annotated image to base64
    _, buffer = cv2.imencode(".jpg", annotated)
    encoded_image = base64.b64encode(buffer).decode("utf-8")

    # Build defect summary
    boxes = results[0].boxes
    class_names = model.names
    detections = []

    if len(boxes) > 0:
        defect_data = {}
        for box in boxes:
            name = class_names[int(box.cls)]
            conf = round(float(box.conf), 3)
            if name not in defect_data:
                defect_data[name] = {"count": 0, "confidences": []}
            defect_data[name]["count"] += 1
            defect_data[name]["confidences"].append(conf)

        for name, data in defect_data.items():
            avg_conf = round(
                sum(data["confidences"]) / len(data["confidences"]), 3
            )
            detections.append({
                "class": name,
                "count": data["count"],
                "avg_confidence": avg_conf
            })

    return {
        "inference_ms": inference_ms,
        "total_defects": len(boxes),
        "detections": detections,
        "annotated_image": encoded_image,
    }


# ── Main detection endpoint ──────────────────────────────────
@app.post("/detect")
async def detect(file: UploadFile = File(...), confidence: float = 0.4):

    if file.content_type not in ALLOWED_TYPES:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": f"Invalid file type '{file.content_type}'. Please upload a JPEG or PNG image."
            }
        )

    try:
        contents = await file.read()
        result = run_detection(contents, confidence)

        db.log_detection(
            filename=file.filename,
            confidence_threshold=confidence,
            total_defects=result["total_defects"],
            inference_ms=result["inference_ms"],
            detections=result["detections"],
        )

        return JSONResponse({"success": True, **result})

    except ValueError as e:
        return JSONResponse(status_code=400, content={"success": False, "error": str(e)})
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": f"Detection failed: {str(e)}"
            }
        )


# ── Batch detection endpoint ──────────────────────────────────
@app.post("/detect/batch")
async def detect_batch(files: List[UploadFile] = File(...), confidence: float = 0.4):

    if not files:
        return JSONResponse(status_code=400, content={"success": False, "error": "No files uploaded."})

    results = []
    for file in files:
        if file.content_type not in ALLOWED_TYPES:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": f"Invalid file type '{file.content_type}'. Please upload a JPEG or PNG image."
            })
            continue

        try:
            contents = await file.read()
            result = run_detection(contents, confidence)

            db.log_detection(
                filename=file.filename,
                confidence_threshold=confidence,
                total_defects=result["total_defects"],
                inference_ms=result["inference_ms"],
                detections=result["detections"],
            )

            results.append({"filename": file.filename, "success": True, **result})

        except ValueError as e:
            results.append({"filename": file.filename, "success": False, "error": str(e)})
        except Exception as e:
            results.append({"filename": file.filename, "success": False, "error": f"Detection failed: {str(e)}"})

    return JSONResponse({
        "success": True,
        "processed": len(results),
        "total_defects": sum(r.get("total_defects", 0) for r in results if r["success"]),
        "results": results,
    })


# ── Detection history & trend stats ──────────────────────────
@app.get("/history")
def history(limit: int = 50):
    return JSONResponse({"success": True, "history": db.get_history(limit=limit)})


@app.get("/stats")
def stats():
    return JSONResponse({"success": True, **db.get_stats()})