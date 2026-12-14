
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# =====================================
# PROJECT CONFIGURATION
# =====================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_YAML = PROJECT_DIR / "config" / "data.yaml"

RUN_DIR = PROJECT_DIR / "runs"

RUN_NAME = "yolo26n_obb_augmented"

# =====================================
# CHECK ENVIRONMENT
# =====================================

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("GPU:", torch.cuda.get_device_name(0))

if not DATA_YAML.exists():
    raise FileNotFoundError(DATA_YAML)

with open(DATA_YAML, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

dataset_root = Path(config["path"])

for split in ["train", "val", "test"]:
    if split not in config:
        raise ValueError(f"Missing {split} in data.yaml")

    image_dir = dataset_root / config[split]

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

print("\nDataset paths verified.")

# =====================================
# LOAD PRETRAINED MODEL
# =====================================

model = YOLO("yolo26n-obb.pt")

# =====================================
# TRAINING
# =====================================

results = model.train(
    data=str(DATA_YAML),

    # Training settings
    epochs=100,
    imgsz=640,
    batch=1,
    patience=25,

    # Hardware settings
    device=0,
    workers=0,
    amp=True,
    cache=False,

    # Optimizer
    optimizer="AdamW",
    lr0=0.001,
    weight_decay=0.0005,

    # Augmentation
    fliplr=0.5,
    flipud=0.0,
    degrees=10.0,
    translate=0.1,
    scale=0.4,

    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.3,

    mosaic=0.5,
    mixup=0.0,
    close_mosaic=10,

    # Reproducibility
    seed=42,
    deterministic=True,

    # Output
    project=str(RUN_DIR),
    name=RUN_NAME,
    exist_ok=False,

    save=True,
    plots=True,
    val=True
)

print("\nTRAINING COMPLETED")
print("Results:", RUN_DIR / RUN_NAME)
print("Best model:",
      RUN_DIR / RUN_NAME / "weights" / "best.pt")
