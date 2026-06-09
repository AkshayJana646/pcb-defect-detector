import os
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
images_dir = os.path.join(BASE_DIR, "dataset", "valid", "images")
images = sorted(os.listdir(images_dir))[:3]

print("== /detect/batch ==", flush=True)
files = [("files", (name, open(os.path.join(images_dir, name), "rb"), "image/jpeg")) for name in images]
try:
    resp = requests.post("http://localhost:8001/detect/batch", files=files, params={"confidence": 0.4}, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    print("success:  ", data["success"])
    print("processed:", data["processed"])
    print("total_defects (all images):", data["total_defects"])
    for r in data["results"]:
        if r["success"]:
            print(f"  {r['filename']:<70} defects={r['total_defects']:<3} ms={r['inference_ms']}")
        else:
            print(f"  {r['filename']:<70} ERROR: {r['error']}")
finally:
    for _, (_, fh, _) in files:
        fh.close()

print("\n== /history ==", flush=True)
resp = requests.get("http://localhost:8001/history", params={"limit": 5}, timeout=30)
resp.raise_for_status()
data = resp.json()
print("success:", data["success"])
for run in data["history"]:
    print(f"  #{run['id']:<3} {run['filename']:<70} defects={run['total_defects']:<3} conf_thresh={run['confidence_threshold']} ms={run['inference_ms']}")

print("\n== /stats ==", flush=True)
resp = requests.get("http://localhost:8001/stats", timeout=30)
resp.raise_for_status()
data = resp.json()
print("success:               ", data["success"])
print("total_images_processed:", data["total_images_processed"])
print("total_defects_found:   ", data["total_defects_found"])
print("avg_inference_ms:      ", data["avg_inference_ms"])
print("defects_by_class:")
for c in data["defects_by_class"]:
    print(f"  {c['class']:<20} total_count={c['total_count']:<5} avg_confidence={c['avg_confidence']}")
