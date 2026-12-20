"""
CourtVision — Standalone YOLOv8 Model Training & Validation Script
------------------------------------------------------------------
CSC 126 Final Project: Graphics and Visual Computing (Section AIY1J1)
Team: Valdehueza, Aldis S. | Monter, Jiefhox G. | Egay, Laurence Paul Jigger

Trains and validates a YOLOv8 object detection model on our customized
4-class basketball dataset (['Ball', 'Hoop', 'Player', 'Ref']).

Default configuration matches our verified Google Colab Tesla T4 training run:
    - Model Variant : yolov8n.pt (YOLOv8 Nano)
    - Epochs        : 50
    - Image Size    : 640 x 640
    - Batch Size    : 16

Example Usage:
    python src/train.py --data dataset/data.yaml --model yolov8n.pt --epochs 50 --batch 16
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Ensure project root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from ultralytics import YOLO

from src.config import (
    DEFAULT_DATA_YAML,
    DEFAULT_WEIGHTS_PATH,
    MODELS_DIR,
    TRAINING_RESULTS_DIR,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and validate a YOLOv8 model for CourtVision basketball object detection."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help="Path to YOLOv8 dataset data.yaml file (default: dataset/data.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        help="Pretrained YOLOv8 variant to fine-tune (default: yolov8n.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (rubric: 20-50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input resolution (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Mini-batch size (default: 16)")
    parser.add_argument("--project", type=str, default="runs/detect", help="Ultralytics output root directory")
    parser.add_argument("--name", type=str, default="courtvision_yolov8n", help="Run folder name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def print_validation_summary(metrics) -> None:
    """Print Precision, Recall, mAP50, mAP50-95, and Speed timing clearly."""
    box = metrics.box
    speed = getattr(metrics, "speed", {})

    print("\n" + "=" * 72)
    print("COURTVISION — VALIDATION SUMMARY (best.pt)")
    print("=" * 72)
    print(f"Overall Precision (P)  : {box.mp:.4f}")
    print(f"Overall Recall    (R)  : {box.mr:.4f}")
    print(f"Overall mAP50          : {box.map50:.4f}")
    print(f"Overall mAP50-95       : {box.map:.4f}")

    if speed:
        pre_ms = speed.get("preprocess", 0.0)
        inf_ms = speed.get("inference", 0.0)
        post_ms = speed.get("postprocess", 0.0)
        fps = 1000.0 / inf_ms if inf_ms > 0 else 0.0
        print("-" * 72)
        print(
            f"Speed: {pre_ms:.2f}ms preprocess, {inf_ms:.2f}ms inference, "
            f"{post_ms:.2f}ms postprocess per image (~{fps:.1f} FPS)"
        )

    names = getattr(metrics, "names", {})
    if hasattr(box, "ap_class_index") and len(box.ap_class_index) > 0:
        print("-" * 72)
        print(f"{'Class':<14} {'Precision':>10} {'Recall':>10} {'mAP50':>10} {'mAP50-95':>10}")
        for idx, cls_id in enumerate(box.ap_class_index):
            cls_name = names.get(int(cls_id), f"class_{cls_id}")
            p, r, ap50, ap = box.class_result(idx)
            print(f"{cls_name:<14} {p:>10.4f} {r:>10.4f} {ap50:>10.4f} {ap:>10.4f}")
    print("=" * 72 + "\n")


def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset config not found at '{args.data}'.\n"
            "Unzip your Roboflow YOLOv8 export into 'dataset/' so 'dataset/data.yaml' exists."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no CUDA GPU detected)"

    print("=" * 72)
    print("COURTVISION — YOLOv8 TRAINING CONFIGURATION")
    print("=" * 72)
    print(f"Hardware Device : {hw_name} (device={device})")
    print(f"Model Variant   : {args.model}")
    print(f"Dataset YAML    : {args.data.resolve()}")
    print(f"Hyperparameters : epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, seed={args.seed}")
    print("=" * 72)

    # 1. Load pretrained YOLOv8 weights (transfer learning from COCO)
    model = YOLO(args.model)

    # 2. Train the model
    train_results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        plots=True,
        exist_ok=True,
    )

    save_dir = Path(train_results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights at {best_weights}, but file was not created.")

    # 3. Copy best.pt into models/best.pt and archive key plots into outputs/training_results/
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, DEFAULT_WEIGHTS_PATH)
    print(f"[Saved] Copied best weights -> {DEFAULT_WEIGHTS_PATH}")

    TRAINING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for artifact_name in [
        "results.csv",
        "results.png",
        "results.svg",
        "confusion_matrix.png",
        "confusion_matrix.svg",
        "confusion_matrix_normalized.png",
        "confusion_matrix_normalized.svg",
        "PR_curve.png",
        "BoxPR_curve.png",
        "val_batch0_pred.jpg",
    ]:
        src_file = save_dir / artifact_name
        if src_file.exists():
            shutil.copy2(src_file, TRAINING_RESULTS_DIR / artifact_name)

    # 4. Run final validation using best.pt to capture exact P, R, mAP50, and Inference Speed
    best_model = YOLO(str(best_weights))
    val_metrics = best_model.val(data=str(args.data.resolve()), imgsz=args.imgsz, device=device)
    print_validation_summary(val_metrics)


if __name__ == "__main__":
    main()
