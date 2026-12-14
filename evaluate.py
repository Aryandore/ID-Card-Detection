
from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[0]

MODEL_PATH = PROJECT_DIR / "models" / "best.pt"
DATA_PATH = PROJECT_DIR / "config" / "data.yaml"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

results = model.val(
    data=str(DATA_PATH),
    split="test",
    imgsz=640,
    batch=1,
    device=0,
    workers=0,
    plots=True,
    project=str(PROJECT_DIR / "runs"),
    name="test_evaluation"
)

print("\n========== TEST RESULTS ==========")
print(f"Precision: {results.box.mp:.4f}")
print(f"Recall:    {results.box.mr:.4f}")
print(f"mAP50:     {results.box.map50:.4f}")
print(f"mAP50-95:  {results.box.map:.4f}")
print("==================================")
