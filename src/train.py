import torch
from pathlib import Path
from ultralytics import YOLO

ROOT      = Path(__file__).parent.parent
DATA_YAML = ROOT / "dataset" / "data.yaml"
RUNS_DIR  = ROOT / "runs"

def main():
    if not DATA_YAML.exists():
        print(f"ERROR: data.yaml not found at {DATA_YAML}")
        return

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA not available, training on CPU")

    model = YOLO(str(ROOT / "models" / "yolov8n.pt"))

    model.train(
        data    = str(DATA_YAML),
        epochs  = 100,
        patience= 20,
        imgsz   = 640,
        batch   = 16,
        optimizer = "AdamW",
        lr0     = 0.001,
        project = str(RUNS_DIR),
        name    = "pcb_v1",
        plots   = True,
        verbose = True,
        device  = 0,
        workers = 0,
    )

    best = RUNS_DIR / "pcb_v1" / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights saved to: {best}")


main()