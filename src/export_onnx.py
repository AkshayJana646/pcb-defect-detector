from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
WEIGHTS = ROOT / "runs" / "pcb_v1-3" / "weights" / "best.pt"


def main():
    if not WEIGHTS.exists():
        print(f"ERROR: weights not found at {WEIGHTS}")
        return

    model = YOLO(str(WEIGHTS))
    onnx_path = model.export(format="onnx", imgsz=640, dynamic=True, simplify=True)
    print(f"\nExported ONNX model to: {onnx_path}")


main()
