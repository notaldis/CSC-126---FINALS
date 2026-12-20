"""
CourtVision Configuration Module
--------------------------------
Centralized paths, class definitions, color palette, and project metadata
aligned with our customized Roboflow YOLOv8 dataset (CourtVision-Basketball-Detection).
"""

from pathlib import Path
from typing import Dict, List, Tuple

# Project root directory (CourtVision-CSC126/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Standard project folders
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TRAINING_RESULTS_DIR = OUTPUTS_DIR / "training_results"
UNSEEN_PREDICTIONS_DIR = OUTPUTS_DIR / "unseen_predictions"
TEST_MEDIA_DIR = PROJECT_ROOT / "test_media"

DEFAULT_WEIGHTS_PATH = MODELS_DIR / "best.pt"
DEFAULT_DATA_YAML = DATASET_DIR / "data.yaml"

# Exact class order from Roboflow data.yaml (nc: 4)
CLASS_NAMES: List[str] = ["Ball", "Hoop", "Player", "Ref"]

# Distinct, high-contrast BGR colors for OpenCV 2D graphics rendering
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Ball": (26, 107, 255),     # Vibrant Basketball Orange (#FF6B1A)
    "Hoop": (94, 197, 34),      # Court Emerald Green       (#22C55E)
    "Player": (248, 189, 56),   # Electric Sky Blue         (#38BDF8)
    "Ref": (249, 121, 232),     # Official Magenta          (#E879F9)
}

# Matching HEX colors for Streamlit UI badges & charts
CLASS_COLORS_HEX: Dict[str, str] = {
    "Ball": "#FF6B1A",
    "Hoop": "#22C55E",
    "Player": "#38BDF8",
    "Ref": "#E879F9",
}

DEFAULT_COLOR_BGR: Tuple[int, int, int] = (200, 200, 200)

# Default inference parameters
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
LOW_CONF_REVIEW_THRESHOLD = 0.45  # Flags borderline detections for error analysis

# Academic & Team Metadata
PROJECT_INFO = {
    "title": "CourtVision: Real-Time Basketball Object Detection Using YOLOv8",
    "course": "CSC 126 — Graphics and Visual Computing",
    "section": "AIY1J1",
    "instructor": "Ma'am Princess Beverly R. Ala-an",
    "members": [
        "Valdehueza, Aldis S.",
        "Monter, Jiefhox G.",
        "Egay, Laurence Paul Jigger",
    ],
    "dataset_source_name": "Basketball Players Image Dataset (Roboflow Universe)",
    "dataset_source_url": "https://universe.roboflow.com/roboflow-universe-projects/basketball-players-fy4c2/dataset/12",
    "dataset_license": "CC BY 4.0",
    "model_variant": "YOLOv8n (yolov8n.pt)",
    "epochs": 50,
    "imgsz": 640,
    "batch_size": 16,
}

# Verified validation metrics from Google Colab T4 training (best.pt, 32 val images / 348 instances)
VERIFIED_VAL_METRICS = {
    "overall": {
        "images": 32,
        "instances": 348,
        "precision": 0.880,
        "recall": 0.702,
        "map50": 0.799,
        "map50_95": 0.504,
        "preprocess_ms": 0.1,
        "inference_ms": 1.3,
        "postprocess_ms": 0.5,
    },
    "per_class": [
        {"Class": "Ball", "Instances": 18, "Precision": 0.832, "Recall": 0.333, "mAP50": 0.469, "mAP50-95": 0.239},
        {"Class": "Hoop", "Instances": 22, "Precision": 0.886, "Recall": 0.864, "mAP50": 0.968, "mAP50-95": 0.649},
        {"Class": "Player", "Instances": 253, "Precision": 0.915, "Recall": 0.810, "mAP50": 0.886, "mAP50-95": 0.547},
        {"Class": "Ref", "Instances": 55, "Precision": 0.888, "Recall": 0.800, "mAP50": 0.873, "mAP50-95": 0.582},
    ],
}


def get_class_color_bgr(class_name: str) -> Tuple[int, int, int]:
    """Return consistent BGR color for a class name (case-insensitive)."""
    for key, bgr in CLASS_COLORS_BGR.items():
        if key.lower() == class_name.lower():
            return bgr
    return DEFAULT_COLOR_BGR
