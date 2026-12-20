"""
CourtVision 2D Graphics & Telemetry Overlay Renderer
----------------------------------------------------
Applies clean computer graphics overlays onto detected basketball images/frames:
- Color-coded bounding boxes with crisp corner brackets
- High-contrast label pills (class name + confidence score)
- Optional semi-transparent top telemetry HUD bar via OpenCV alpha blending
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from src.config import CLASS_NAMES, get_class_color_bgr


def _draw_corner_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple,
    thickness: int,
) -> None:
    """Draw subtle broadcast-style corner accents around a bounding box."""
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    corner_len = max(8, min(22, int(min(box_w, box_h) * 0.22)))
    accent_t = thickness + 1

    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, accent_t, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, accent_t, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, accent_t, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, accent_t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, accent_t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, accent_t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, accent_t, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, accent_t, cv2.LINE_AA)


def render_detections(
    image_bgr: np.ndarray,
    detections: List[Dict],
    inference_ms: Optional[float] = None,
    conf_threshold: float = 0.25,
    show_hud: bool = True,
    selected_classes: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """
    Render bounding boxes, confidence pills, and optional HUD onto a BGR image.

    Parameters
    ----------
    image_bgr : np.ndarray
        Source frame in OpenCV BGR color space.
    detections : list of dict
        Each dict contains: 'class_name', 'confidence', 'xyxy' -> [x1, y1, x2, y2].
    inference_ms : float, optional
        Model inference latency in milliseconds (displayed in HUD).
    conf_threshold : float
        Active confidence threshold shown in HUD.
    show_hud : bool
        If True, composites a semi-transparent top telemetry strip.
    selected_classes : sequence of str, optional
        If provided, only renders detections whose class_name is in this set.
    """
    canvas = image_bgr.copy()
    img_h, img_w = canvas.shape[:2]

    # Scale stroke & font proportionally so both 640p and 1080p/4K phone photos look sharp
    scale_factor = max(0.55, min(1.35, img_w / 1000.0))
    box_thickness = max(2, int(round(2 * scale_factor)))
    font_scale = 0.55 * scale_factor
    font_thickness = max(1, int(round(1.6 * scale_factor)))

    allowed = {c.lower() for c in selected_classes} if selected_classes is not None else None
    counts: Counter = Counter()

    for det in detections:
        cls_name = det["class_name"]
        if allowed is not None and cls_name.lower() not in allowed:
            continue

        conf = float(det["confidence"])
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        x1 = max(0, min(img_w - 1, x1))
        y1 = max(0, min(img_h - 1, y1))
        x2 = max(0, min(img_w - 1, x2))
        y2 = max(0, min(img_h - 1, y2))

        counts[cls_name] += 1
        color = get_class_color_bgr(cls_name)

        # Thin outer rectangle + corner brackets for clean visual hierarchy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, box_thickness - 1), cv2.LINE_AA)
        _draw_corner_brackets(canvas, x1, y1, x2, y2, color, box_thickness)

        # Label pill
        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        pad_x, pad_y = int(6 * scale_factor), int(4 * scale_factor)

        pill_y2 = y1 - 2 if y1 - th - 2 * pad_y >= 0 else min(img_h - 1, y1 + th + 2 * pad_y + 4)
        pill_y1 = max(0, pill_y2 - th - 2 * pad_y)
        pill_x1 = x1
        pill_x2 = min(img_w - 1, x1 + tw + 2 * pad_x)

        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        # Choose dark text on bright fills (Sky Blue / Green / Magenta), white on darker fills
        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (15, 23, 42) if luminance > 155 else (255, 255, 255)

        cv2.putText(
            canvas,
            label,
            (pill_x1 + pad_x, pill_y2 - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    if show_hud:
        hud_height = max(36, int(round(44 * scale_factor)))
        overlay = canvas.copy()
        # Dark slate top bar with subtle basketball-orange bottom accent line
        cv2.rectangle(overlay, (0, 0), (img_w, hud_height), (23, 19, 15), -1)
        canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)
        cv2.line(canvas, (0, hud_height), (img_w, hud_height), (26, 107, 255), max(2, int(2 * scale_factor)))

        # Build compact telemetry string
        count_parts = [f"{name}: {counts.get(name, 0)}" for name in CLASS_NAMES]
        left_text = "COURTVISION  |  " + "  |  ".join(count_parts)

        hud_font = 0.52 * scale_factor
        hud_thick = max(1, int(round(1.5 * scale_factor)))
        text_y = int(hud_height * 0.68)

        cv2.putText(
            canvas,
            left_text,
            (int(12 * scale_factor), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            hud_font,
            (245, 247, 250),
            hud_thick,
            cv2.LINE_AA,
        )

        if inference_ms is not None and inference_ms > 0:
            fps = 1000.0 / inference_ms
            right_text = f"Infer: {inference_ms:.1f}ms ({fps:.1f} FPS) | Conf>={conf_threshold:.2f}"
        else:
            right_text = f"Conf>={conf_threshold:.2f}"

        (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, hud_font, hud_thick)
        if img_w - rw - int(14 * scale_factor) > int(img_w * 0.52):
            cv2.putText(
                canvas,
                right_text,
                (img_w - rw - int(12 * scale_factor), text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                hud_font,
                (148, 210, 255),
                hud_thick,
                cv2.LINE_AA,
            )

    return canvas
