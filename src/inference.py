"""
CourtVision — Standalone YOLOv8 Inference & Unseen Testing Script
-----------------------------------------------------------------
CSC 126 Final Project: Graphics and Visual Computing (Section AIY1J1)
Team: Valdehueza, Aldis S. | Monter, Jiefhox G. | Egay, Laurence Paul Jigger

Runs trained weights (models/best.pt) on unseen student-captured images,
folders of images, videos, or a live webcam stream, rendering our custom
CourtVision 2D HUD overlay and exporting a structured CSV analysis report
(for Instruction #7 error, confidence, and limitation analysis).

Example Usage:
    # Single unseen photo:
    python src/inference.py --source test_media/court_shot1.jpg

    # Entire folder of unseen student-captured photos & videos:
    python src/inference.py --source test_media/ --conf 0.25

    # Single unseen basketball video:
    python src/inference.py --source test_media/pickup_game.mp4 --conf 0.25
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import (
    CLASS_NAMES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_WEIGHTS_PATH,
    LOW_CONF_REVIEW_THRESHOLD,
    UNSEEN_PREDICTIONS_DIR,
)
from src.visualizer import render_detections

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def extract_detections(result, model_names: Dict[int, str]) -> List[Dict]:
    """Convert an Ultralytics Result object into a clean list of detection dicts."""
    detections: List[Dict] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    xyxy_list = result.boxes.xyxy.cpu().numpy()
    conf_list = result.boxes.conf.cpu().numpy()
    cls_list = result.boxes.cls.cpu().numpy().astype(int)

    for xyxy, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
        cls_name = model_names.get(int(cls_id), CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}")
        detections.append(
            {
                "class_id": int(cls_id),
                "class_name": str(cls_name),
                "confidence": float(conf),
                "xyxy": [float(v) for v in xyxy],
            }
        )
    # Sort highest confidence first for readable reporting
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def run_image_inference(
    model: YOLO,
    image_path: Path,
    output_dir: Path,
    conf: float,
    iou: float,
    imgsz: int,
    show_hud: bool,
) -> Tuple[Path, Dict]:
    """Run inference on a single image, save annotated output, and return metrics."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Unable to read image file: {image_path}")

    results = model.predict(source=image_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    res = results[0]
    detections = extract_detections(res, model.names)

    speed = getattr(res, "speed", {})
    pre_ms = float(speed.get("preprocess", 0.0))
    inf_ms = float(speed.get("inference", 0.0))
    post_ms = float(speed.get("postprocess", 0.0))

    annotated = render_detections(
        image_bgr=image_bgr,
        detections=detections,
        inference_ms=inf_ms,
        conf_threshold=conf,
        show_hud=show_hud,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"pred_{image_path.stem}.jpg"
    cv2.imwrite(str(out_path), annotated)

    counts = Counter(d["class_name"] for d in detections)
    avg_conf = float(np.mean([d["confidence"] for d in detections])) if detections else 0.0
    low_conf_count = sum(1 for d in detections if d["confidence"] < LOW_CONF_REVIEW_THRESHOLD)

    summary = {
        "file": image_path.name,
        "type": "image",
        "total_detections": len(detections),
        "Ball": counts.get("Ball", 0),
        "Hoop": counts.get("Hoop", 0),
        "Player": counts.get("Player", 0),
        "Ref": counts.get("Ref", 0),
        "avg_confidence": round(avg_conf, 4),
        "low_conf_flags": low_conf_count,
        "preprocess_ms": round(pre_ms, 2),
        "inference_ms": round(inf_ms, 2),
        "postprocess_ms": round(post_ms, 2),
        "output_path": str(out_path),
    }

    print(
        f"[IMAGE] {image_path.name:<28} | Detections: {len(detections):2d} "
        f"(Ball:{counts['Ball']} Hoop:{counts['Hoop']} Player:{counts['Player']} Ref:{counts['Ref']}) | "
        f"AvgConf: {avg_conf:.2f} | Infer: {inf_ms:.1f}ms | LowConf(<{LOW_CONF_REVIEW_THRESHOLD}): {low_conf_count}"
    )
    return out_path, summary


def run_video_inference(
    model: YOLO,
    video_path: Path,
    output_dir: Path,
    conf: float,
    iou: float,
    imgsz: int,
    show_hud: bool,
) -> Tuple[Path, Dict]:
    """Process an unseen video frame-by-frame, render HUD overlays, and return telemetry."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"pred_{video_path.stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    frame_idx = 0
    inf_times: List[float] = []
    pre_times: List[float] = []
    post_times: List[float] = []
    all_confs: List[float] = []
    total_counts: Counter = Counter()
    low_conf_total = 0

    print(f"[VIDEO] Processing {video_path.name} ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
        res = results[0]
        detections = extract_detections(res, model.names)

        speed = getattr(res, "speed", {})
        pre_ms = float(speed.get("preprocess", 0.0))
        inf_ms = float(speed.get("inference", 0.0))
        post_ms = float(speed.get("postprocess", 0.0))
        pre_times.append(pre_ms)
        inf_times.append(inf_ms)
        post_times.append(post_ms)

        for d in detections:
            total_counts[d["class_name"]] += 1
            all_confs.append(d["confidence"])
            if d["confidence"] < LOW_CONF_REVIEW_THRESHOLD:
                low_conf_total += 1

        annotated = render_detections(
            image_bgr=frame,
            detections=detections,
            inference_ms=inf_ms,
            conf_threshold=conf,
            show_hud=show_hud,
        )
        writer.write(annotated)
        frame_idx += 1

    cap.release()
    writer.release()

    avg_inf = float(np.mean(inf_times)) if inf_times else 0.0
    avg_pre = float(np.mean(pre_times)) if pre_times else 0.0
    avg_post = float(np.mean(post_times)) if post_times else 0.0
    avg_conf = float(np.mean(all_confs)) if all_confs else 0.0
    eff_fps = 1000.0 / avg_inf if avg_inf > 0 else 0.0

    summary = {
        "file": video_path.name,
        "type": f"video ({frame_idx} frames)",
        "total_detections": sum(total_counts.values()),
        "Ball": total_counts.get("Ball", 0),
        "Hoop": total_counts.get("Hoop", 0),
        "Player": total_counts.get("Player", 0),
        "Ref": total_counts.get("Ref", 0),
        "avg_confidence": round(avg_conf, 4),
        "low_conf_flags": low_conf_total,
        "preprocess_ms": round(avg_pre, 2),
        "inference_ms": round(avg_inf, 2),
        "postprocess_ms": round(avg_post, 2),
        "output_path": str(out_path),
    }

    print(
        f"[DONE ] {video_path.name} -> {out_path.name} | "
        f"Avg Infer: {avg_inf:.1f}ms ({eff_fps:.1f} FPS) | AvgConf: {avg_conf:.2f}"
    )
    return out_path, summary


def save_csv_report(rows: List[Dict], output_dir: Path) -> Path:
    report_path = output_dir / "predictions_summary.csv"
    if not rows:
        return report_path
    fieldnames = list(rows[0].keys())
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CourtVision YOLOv8 inference on unseen student-captured images or videos."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help="Path to trained YOLOv8 weights (default: models/best.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to an image, video, directory of media, or '0' for webcam",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU_THRESHOLD, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution (default: 640)")
    parser.add_argument(
        "--output",
        type=Path,
        default=UNSEEN_PREDICTIONS_DIR,
        help="Output folder for annotated predictions and CSV report",
    )
    parser.add_argument("--no-hud", action="store_true", help="Disable the top CourtVision telemetry HUD bar")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Trained weights not found at '{args.weights}'.\n"
            "Place your Colab-trained 'best.pt' file inside 'models/best.pt'."
        )

    model = YOLO(str(args.weights))
    show_hud = not args.no_hud

    print("=" * 78)
    print("COURTVISION — YOLOv8 UNSEEN MEDIA INFERENCE")
    print("=" * 78)
    print(f"Weights : {args.weights.resolve()}")
    print(f"Classes : {model.names}")
    print(f"Config  : conf={args.conf}, iou={args.iou}, imgsz={args.imgsz}, hud={show_hud}")
    print("-" * 78)

    # Optional live webcam mode
    if args.source == "0":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam (index 0).")
        print("Live webcam mode active. Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = model.predict(source=frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)[0]
            dets = extract_detections(res, model.names)
            inf_ms = float(getattr(res, "speed", {}).get("inference", 0.0))
            vis = render_detections(frame, dets, inference_ms=inf_ms, conf_threshold=args.conf, show_hud=show_hud)
            cv2.imshow("CourtVision Live Detection (Press Q to Quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    src_path = Path(args.source)
    if not src_path.exists():
        raise FileNotFoundError(f"Input source not found: {src_path}")

    media_files: List[Path] = []
    if src_path.is_dir():
        media_files = sorted(
            [p for p in src_path.iterdir() if p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)]
        )
    else:
        media_files = [src_path]

    if not media_files:
        print(f"No supported image or video files found in: {src_path}")
        return

    summary_rows: List[Dict] = []
    for media_file in media_files:
        ext = media_file.suffix.lower()
        if ext in IMAGE_EXTS:
            _, row = run_image_inference(model, media_file, args.output, args.conf, args.iou, args.imgsz, show_hud)
            summary_rows.append(row)
        elif ext in VIDEO_EXTS:
            _, row = run_video_inference(model, media_file, args.output, args.conf, args.iou, args.imgsz, show_hud)
            summary_rows.append(row)

    report_path = save_csv_report(summary_rows, args.output)
    print("-" * 78)
    print(f"Processed {len(summary_rows)} file(s). Annotated outputs saved to: {args.output.resolve()}")
    print(f"Summary CSV exported to: {report_path.resolve()}")
    print("=" * 78)


if __name__ == "__main__":
    main()
