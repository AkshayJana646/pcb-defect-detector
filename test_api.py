import sys
import os
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
images_dir = os.path.join(BASE_DIR, "dataset", "valid", "images")

try:
    images = sorted(os.listdir(images_dir))
    if not images:
        print("ERROR: No images found in", images_dir, flush=True)
        sys.exit(1)
    first_image = images[0]
    image_path = os.path.join(images_dir, first_image)
except FileNotFoundError:
    print(f"ERROR: Images directory not found: {images_dir}", flush=True)
    sys.exit(1)

print(f"Testing with:   {first_image}", flush=True)

try:
    with open(image_path, "rb") as f:
        response = requests.post(
            "http://localhost:8001/detect",
            files={"file": (first_image, f, "image/jpeg")},
            params={"confidence": 0.4},
            timeout=60,
        )
    response.raise_for_status()
except requests.exceptions.ConnectionError:
    print("ERROR: Cannot connect to http://localhost:8001 — is the FastAPI server running?", flush=True)
    sys.exit(1)
except requests.exceptions.HTTPError:
    print(f"ERROR: HTTP {response.status_code}: {response.text[:500]}", flush=True)
    sys.exit(1)
except Exception as e:
    print(f"ERROR: {e}", flush=True)
    sys.exit(1)

try:
    data = response.json()
except Exception as e:
    print(f"ERROR: Could not parse JSON response: {e}", flush=True)
    print(f"Raw response: {response.text[:500]}", flush=True)
    sys.exit(1)

print(f"Success:        {data.get('success')}", flush=True)
print(f"Total defects:  {data.get('total_defects')}", flush=True)
print(f"Inference ms:   {data.get('inference_ms')}", flush=True)
print("Detections:", flush=True)
for d in data.get("detections", []):
    print(f"  {d['class']:<20} count: {d['count']}  avg_confidence: {d['avg_confidence']:.3f}", flush=True)
