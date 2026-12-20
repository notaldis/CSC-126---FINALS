"""
CourtVision (CSC 126 Final Project) — Phase 2: YOLOv8 Dataset Inspector
-----------------------------------------------------------------------
Inspects an exported YOLOv8 dataset folder and generates:
1. Complete folder structure & train/valid/test split summary
2. Parsed data.yaml configuration & class mapping
3. Per-class bounding-box instance counts (class balance check)
4. Sample raw YOLO label breakdown (class_id, x_center, y_center, width, height)
5. A clean grid of representative annotated images saved as 'sample_annotations_grid.png'

Usage:
    python scripts/inspect_dataset.py --dataset path/to/roboflow_yolov8_export
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import yaml

# Consistent BGR colors for OpenCV visualization (matched to CourtVision UI)
CLASS_COLORS_BGR = [
    (24, 115, 255),   # Orange  - e.g., Ball
    (60, 210, 80),    # Green   - e.g., Hoop
    (255, 165, 30),   # Blue    - e.g., Player
    (220, 75, 235),   # Magenta - e.g., Ref
    (0, 215, 255),    # Yellow  - fallback
    (255, 255, 80),   # Cyan    - fallback
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_data_yaml(dataset_dir: Path) -> Tuple[Path, dict, List[str]]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Could not find 'data.yaml' in {dataset_dir}. "
            "Make sure you exported the dataset in YOLOv8 format."
        )

    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names.keys())]

    return yaml_path, cfg, names


def find_split_dirs(dataset_dir: Path) -> Dict[str, Tuple[Path, Path]]:
    """Locate train, valid/val, and test image & label folders."""
    splits: Dict[str, Tuple[Path, Path]] = {}
    for canonical, candidates in [
        ("train", ["train"]),
        ("valid", ["valid", "val"]),
        ("test", ["test"]),
    ]:
        for name in candidates:
            img_dir = dataset_dir / name / "images"
            lbl_dir = dataset_dir / name / "labels"
            if img_dir.exists():
                splits[canonical] = (img_dir, lbl_dir)
                break
    return splits


def parse_label_file(lbl_path: Path) -> List[Tuple[int, float, float, float, float]]:
    boxes = []
    if not lbl_path.exists():
        return boxes
    with lbl_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
                boxes.append((cls_id, xc, yc, w, h))
    return boxes


def draw_yolo_boxes(
    image_bgr,
    boxes: List[Tuple[int, float, float, float, float]],
    class_names: List[str],
):
    annotated = image_bgr.copy()
    img_h, img_w = annotated.shape[:2]

    for cls_id, xc, yc, bw, bh in boxes:
        x1 = int((xc - bw / 2.0) * img_w)
        y1 = int((yc - bh / 2.0) * img_h)
        x2 = int((xc + bw / 2.0) * img_w)
        y2 = int((yc + bh / 2.0) * img_h)

        color = CLASS_COLORS_BGR[cls_id % len(CLASS_COLORS_BGR)]
        label = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(y1 - 6, th + 4)
        cv2.rectangle(annotated, (x1, y_text - th - 4), (x1 + tw + 6, y_text + 2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def inspect_dataset(dataset_dir: Path, output_dir: Path, num_samples: int = 6, seed: int = 42) -> None:
    yaml_path, cfg, class_names = load_data_yaml(dataset_dir)
    splits = find_split_dirs(dataset_dir)

    print("=" * 70)
    print("COURTVISION — YOLOv8 DATASET INSPECTION REPORT")
    print("=" * 70)
    print(f"Dataset Path : {dataset_dir.resolve()}")
    print(f"Config File  : {yaml_path.name}")
    print(f"Num Classes  : {len(class_names)}")
    print(f"Class Names  : {class_names}")
    print("-" * 70)

    total_images = 0
    split_counts: Dict[str, int] = {}
    class_counter: Counter = Counter()
    sample_resolutions: Counter = Counter()
    example_label_shown = False

    for split_name, (img_dir, lbl_dir) in splits.items():
        images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        labels = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        split_counts[split_name] = len(images)
        total_images += len(images)

        split_boxes = 0
        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_label_file(lbl_path)
            split_boxes += len(boxes)
            for cls_id, *_ in boxes:
                class_counter[cls_id] += 1

            if not example_label_shown and boxes:
                print(f"\nSample Label File ({split_name}/labels/{lbl_path.name}):")
                for row in boxes[:4]:
                    c_id, xc, yc, w, h = row
                    c_name = class_names[c_id] if c_id < len(class_names) else str(c_id)
                    print(
                        f"  {c_id} {xc:.4f} {yc:.4f} {w:.4f} {h:.4f}  "
                        f"-> class='{c_name}', center=({xc:.2f}, {yc:.2f}), size=({w:.2f}x{h:.2f})"
                    )
                example_label_shown = True

        # Check resolutions on up to 30 images per split
        for img_path in images[:30]:
            im = cv2.imread(str(img_path))
            if im is not None:
                h, w = im.shape[:2]
                sample_resolutions[f"{w}x{h}"] += 1

        print(f"Split [{split_name:5s}] : {len(images):4d} images | {len(labels):4d} label files | {split_boxes:5d} boxes")

    print("-" * 70)
    print(f"Total Images : {total_images}")
    if total_images > 0:
        ratios = " / ".join(
            f"{k}: {v} ({v / total_images * 100:.1f}%)" for k, v in split_counts.items()
        )
        print(f"Split Ratios : {ratios}")
    print(f"Resolutions  : {dict(sample_resolutions)}")

    print("\nPer-Class Bounding Box Instance Counts:")
    for idx, name in enumerate(class_names):
        print(f"  [{idx}] {name:15s}: {class_counter[idx]:5d} annotations")

    # Rubric sanity check (300 - 5,000 images)
    print("-" * 70)
    if 300 <= total_images <= 5000:
        print(f"[PASS] Image count ({total_images}) fits rubric range (300 - 5,000 images).")
    else:
        print(f"[NOTE] Image count ({total_images}) is outside the typical 300 - 5,000 guideline.")

    # Generate representative annotated image grid
    if "train" in splits:
        train_img_dir, train_lbl_dir = splits["train"]
        train_images = sorted([p for p in train_img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        if train_images:
            random.seed(seed)
            chosen = random.sample(train_images, min(num_samples, len(train_images)))
            cols = 3
            rows = (len(chosen) + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
            axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

            for ax, img_path in zip(axes_flat, chosen):
                img_bgr = cv2.imread(str(img_path))
                boxes = parse_label_file(train_lbl_dir / f"{img_path.stem}.txt")
                vis_bgr = draw_yolo_boxes(img_bgr, boxes, class_names)
                vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
                ax.imshow(vis_rgb)
                ax.set_title(f"{img_path.name[:28]} ({len(boxes)} objs)", fontsize=10)
                ax.axis("off")

            for ax in axes_flat[len(chosen):]:
                ax.axis("off")

            plt.suptitle("CourtVision — Representative Annotated Training Samples (YOLOv8)", fontsize=14, fontweight="bold")
            plt.tight_layout()

            output_dir.mkdir(parents=True, exist_ok=True)
            grid_path = output_dir / "sample_annotations_grid.png"
            plt.savefig(grid_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(f"\nSaved representative annotated grid -> {grid_path.resolve()}")

    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a YOLOv8 dataset export for CSC 126.")
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the unzipped YOLOv8 dataset folder containing data.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/dataset_inspection"),
        help="Folder to save the annotated sample grid",
    )
    parser.add_argument("--samples", type=int, default=6, help="Number of sample images to render")
    args = parser.parse_args()
    inspect_dataset(args.dataset, args.output, args.samples)


if __name__ == "__main__":
    main()
