"""
CourtVision Studio — Interactive Basketball Object Detection App (Streamlit)
----------------------------------------------------------------------------
CSC 126 Final Project: Graphics and Visual Computing (Section AIY1J1)
Team: Valdehueza, Aldis S. | Monter, Jiefhox G. | Egay, Laurence Paul Jigger

Run locally:
    streamlit run app/courtvision_app.py
"""

from __future__ import annotations

import base64
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from src.config import (
    CLASS_COLORS_HEX,
    CLASS_NAMES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_WEIGHTS_PATH,
    LOW_CONF_REVIEW_THRESHOLD,
    PROJECT_INFO,
    TRAINING_RESULTS_DIR,
    VERIFIED_VAL_METRICS,
)
from src.inference import extract_detections
from src.visualizer import render_detections

# ---------------------------------------------------------------------------
# Page Setup & Clean Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CourtVision | CSC 126 Basketball Detection",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        .cv-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #2D1B12 100%);
            border: 1px solid #334155;
            border-left: 5px solid #FF6B1A;
            border-radius: 10px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.2rem;
            color: #F8FAFC;
        }
        .cv-header h1 { margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; }
        .cv-header p  { margin: 0.3rem 0 0 0; font-size: 0.92rem; color: #CBD5E1; }
        .cv-pill {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
            margin-top: 6px;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.45);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained YOLOv8n weights...")
def load_yolo_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def display_plot_file(file_path: Path, caption: str) -> None:
    """Render either SVG or raster (PNG/JPG) evaluation plots cleanly."""
    if not file_path.exists():
        return
    if file_path.suffix.lower() == ".svg":
        svg_bytes = file_path.read_bytes()
        b64 = base64.b64encode(svg_bytes).decode("utf-8")
        st.markdown(
            f"""
            <div style="background:#FFFFFF; padding:10px; border-radius:8px; border:1px solid #334155;">
                <img src="data:image/svg+xml;base64,{b64}" style="width:100%; height:auto;" />
            </div>
            <p style="text-align:center; font-size:0.84rem; color:#94A3B8; margin-top:6px;">{caption}</p>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.image(str(file_path), caption=caption, use_container_width=True)


def find_existing_plot(stem_candidates: List[str]) -> Path | None:
    """Look for .svg, .png, or .jpg inside outputs/training_results/."""
    for stem in stem_candidates:
        for ext in [".svg", ".png", ".jpg", ".jpeg"]:
            candidate = TRAINING_RESULTS_DIR / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def classify_confidence_status(conf: float) -> str:
    if conf >= 0.70:
        return "High Confidence"
    if conf >= LOW_CONF_REVIEW_THRESHOLD:
        return "Moderate"
    return "Low (Inspect / Borderline)"


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
pills_html = "".join(
    f'<span class="cv-pill" style="background:{CLASS_COLORS_HEX[c]}22; color:{CLASS_COLORS_HEX[c]}; border:1px solid {CLASS_COLORS_HEX[c]}66;">{c}</span>'
    for c in CLASS_NAMES
)
members_str = " • ".join(PROJECT_INFO["members"])

st.markdown(
    f"""
    <div class="cv-header">
        <h1>🏀 CourtVision — Basketball Object Detection Studio</h1>
        <p>{PROJECT_INFO["course"]} ({PROJECT_INFO["section"]}) &nbsp;|&nbsp; {members_str}</p>
        <div>{pills_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Model Configuration")
    weights_input = st.text_input("Weights File (.pt)", value=str(DEFAULT_WEIGHTS_PATH))
    weights_path = Path(weights_input)

    model: YOLO | None = None
    if weights_path.exists():
        model = load_yolo_model(str(weights_path))
        st.success(f"Loaded `{weights_path.name}` ({len(model.names)} classes)")
    else:
        st.warning(
            f"`{weights_path.name}` not found.\n\n"
            f"Place your trained Colab weights at:\n`models/best.pt`"
        )

    st.divider()
    st.subheader("Inference Controls")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONF_THRESHOLD,
        step=0.05,
        help="Lower values catch harder objects (like small basketballs) but may increase false positives.",
    )
    iou_threshold = st.slider(
        "NMS IoU Threshold",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_IOU_THRESHOLD,
        step=0.05,
        help="Controls Non-Maximum Suppression overlap filtering.",
    )
    show_hud = st.toggle("Show 2D Broadcast Telemetry HUD", value=True)

    st.subheader("Class Filter")
    selected_classes = [
        cls for cls in CLASS_NAMES if st.checkbox(cls, value=True, key=f"filter_{cls}")
    ]

    st.divider()
    st.caption(
        f"**Model:** {PROJECT_INFO['model_variant']}  \n"
        f"**Epochs:** {PROJECT_INFO['epochs']} | **ImgSz:** {PROJECT_INFO['imgsz']}  \n"
        f"**Dataset License:** {PROJECT_INFO['dataset_license']}"
    )

# ---------------------------------------------------------------------------
# Main Application Tabs
# ---------------------------------------------------------------------------
tab_img, tab_vid, tab_perf = st.tabs(
    ["📷 Image Detection Studio", "🎬 Video Analytics Studio", "📊 Model Performance & Dataset"]
)

# ===========================================================================
# TAB 1: IMAGE DETECTION STUDIO
# ===========================================================================
with tab_img:
    st.markdown("Upload an **unseen student-captured basketball image** to inspect detections, confidence scores, and model limitations.")
    uploaded_img = st.file_uploader(
        "Upload Basketball Photo (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="img_uploader",
    )

    if uploaded_img is not None:
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image_bgr is None:
            st.error("Could not decode the uploaded image. Please try another JPG or PNG file.")
        elif model is None:
            st.error("Please place your trained `best.pt` inside `models/best.pt` before running inference.")
        else:
            results = model.predict(
                source=image_bgr,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=640,
                verbose=False,
            )
            res = results[0]
            all_dets = extract_detections(res, model.names)
            filtered_dets = [d for d in all_dets if d["class_name"] in selected_classes]

            speed = getattr(res, "speed", {})
            pre_ms = float(speed.get("preprocess", 0.0))
            inf_ms = float(speed.get("inference", 0.0))
            post_ms = float(speed.get("postprocess", 0.0))

            annotated_bgr = render_detections(
                image_bgr=image_bgr,
                detections=filtered_dets,
                inference_ms=inf_ms,
                conf_threshold=conf_threshold,
                show_hud=show_hud,
                selected_classes=selected_classes,
            )

            counts = Counter(d["class_name"] for d in filtered_dets)

            # KPI Metrics Row
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Total Objects", len(filtered_dets))
            m2.metric("Players", counts.get("Player", 0))
            m3.metric("Ball", counts.get("Ball", 0))
            m4.metric("Hoop", counts.get("Hoop", 0))
            m5.metric("Ref", counts.get("Ref", 0))
            m6.metric("Inference Speed", f"{inf_ms:.1f} ms")

            # Side-by-Side Comparison
            col_orig, col_pred = st.columns(2)
            with col_orig:
                st.subheader("Original Input")
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_pred:
                st.subheader("CourtVision Prediction")
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

            # Timing & Download Bar
            st.caption(
                f"Timing Breakdown — Preprocess: **{pre_ms:.2f} ms** | "
                f"Inference: **{inf_ms:.2f} ms** (~{1000.0 / inf_ms if inf_ms > 0 else 0:.1f} FPS) | "
                f"Postprocess: **{post_ms:.2f} ms**"
            )

            ok, encoded_png = cv2.imencode(".png", annotated_bgr)
            if ok:
                st.download_button(
                    label="⬇️ Download Annotated Image (PNG)",
                    data=encoded_png.tobytes(),
                    file_name=f"courtvision_{Path(uploaded_img.name).stem}.png",
                    mime="image/png",
                )

            # Detailed Detection & Error Analysis Table
            st.subheader("Detection Inspector & Confidence Analysis")
            if filtered_dets:
                rows = []
                for idx, d in enumerate(filtered_dets, start=1):
                    x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
                    rows.append(
                        {
                            "#": idx,
                            "Class": d["class_name"],
                            "Confidence": round(d["confidence"], 4),
                            "Confidence (%)": f"{d['confidence'] * 100:.1f}%",
                            "Bounding Box [x1, y1, x2, y2]": f"[{x1}, {y1}, {x2}, {y2}]",
                            "Review Status": classify_confidence_status(d["confidence"]),
                        }
                    )
                df_dets = pd.DataFrame(rows)
                st.dataframe(df_dets, use_container_width=True, hide_index=True)

                low_count = sum(1 for d in filtered_dets if d["confidence"] < LOW_CONF_REVIEW_THRESHOLD)
                if low_count > 0:
                    st.info(
                        f"**Error-Analysis Hint:** {low_count} detection(s) scored below `{LOW_CONF_REVIEW_THRESHOLD:.2f}`. "
                        "Try adjusting the Confidence Threshold slider in the sidebar to inspect borderline hits vs. missed objects."
                    )
            else:
                st.warning(
                    "No objects detected at the current confidence threshold. "
                    "Try lowering the Confidence Threshold slider to inspect missed detections or domain-shift limitations."
                )
    else:
        st.info("Upload a student-captured basketball image above to run live YOLOv8n detection.")

# ===========================================================================
# TAB 2: VIDEO ANALYTICS STUDIO
# ===========================================================================
with tab_vid:
    st.markdown("Upload a short **unseen student-captured basketball clip (MP4/MOV)** for frame-by-frame object detection and telemetry.")
    uploaded_vid = st.file_uploader(
        "Upload Basketball Video (MP4, MOV, AVI)",
        type=["mp4", "mov", "avi"],
        key="vid_uploader",
    )

    if uploaded_vid is not None:
        if model is None:
            st.error("Please place your trained `best.pt` inside `models/best.pt` before processing videos.")
        elif st.button("▶ Run CourtVision Video Detection", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix) as tmp_in:
                tmp_in.write(uploaded_vid.read())
                input_video_path = Path(tmp_in.name)

            cap = cv2.VideoCapture(str(input_video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

            tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            output_video_path = Path(tmp_out.name)
            tmp_out.close()

            # Try browser-friendly H.264 ('avc1'), fallback safely to 'mp4v'
            writer = cv2.VideoWriter(str(output_video_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
            if not writer.isOpened():
                writer = cv2.VideoWriter(str(output_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

            progress = st.progress(0, text="Processing video frames with YOLOv8n...")
            inf_times: List[float] = []
            frame_player_counts: List[int] = []
            frames_with_ball = 0
            frames_with_hoop = 0
            processed = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                res = model.predict(
                    source=frame,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    imgsz=640,
                    verbose=False,
                )[0]
                dets = [d for d in extract_detections(res, model.names) if d["class_name"] in selected_classes]
                inf_ms = float(getattr(res, "speed", {}).get("inference", 0.0))
                inf_times.append(inf_ms)

                c = Counter(d["class_name"] for d in dets)
                frame_player_counts.append(c.get("Player", 0))
                if c.get("Ball", 0) > 0:
                    frames_with_ball += 1
                if c.get("Hoop", 0) > 0:
                    frames_with_hoop += 1

                annotated = render_detections(
                    image_bgr=frame,
                    detections=dets,
                    inference_ms=inf_ms,
                    conf_threshold=conf_threshold,
                    show_hud=show_hud,
                    selected_classes=selected_classes,
                )
                writer.write(annotated)
                processed += 1
                if processed % 3 == 0 or processed == total_frames:
                    progress.progress(
                        min(1.0, processed / total_frames),
                        text=f"Processed frame {processed}/{total_frames}...",
                    )

            cap.release()
            writer.release()
            progress.empty()

            avg_inf = float(np.mean(inf_times)) if inf_times else 0.0
            eff_fps = 1000.0 / avg_inf if avg_inf > 0 else 0.0
            ball_rate = (frames_with_ball / max(1, processed)) * 100.0
            hoop_rate = (frames_with_hoop / max(1, processed)) * 100.0

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Frames Processed", processed)
            k2.metric("Avg Inference", f"{avg_inf:.1f} ms")
            k3.metric("Throughput", f"{eff_fps:.1f} FPS")
            k4.metric("Peak Players", max(frame_player_counts) if frame_player_counts else 0)
            k5.metric("Ball Visible Rate", f"{ball_rate:.1f}%")

            video_bytes = output_video_path.read_bytes()
            st.video(video_bytes)
            st.download_button(
                label="⬇️ Download Annotated Video (MP4)",
                data=video_bytes,
                file_name=f"courtvision_{Path(uploaded_vid.name).stem}.mp4",
                mime="video/mp4",
            )
            st.caption(
                f"Hoop detected in **{hoop_rate:.1f}%** of frames • Ball detected in **{ball_rate:.1f}%** of frames. "
                "Lower ball visibility rates across motion clips typically reflect fast ball motion blur and small pixel area."
            )

# ===========================================================================
# TAB 3: MODEL PERFORMANCE & DATASET OVERVIEW
# ===========================================================================
with tab_perf:
    st.subheader("Verified Validation Results (`YOLOv8n`, 50 Epochs, Tesla T4 GPU)")
    ov = VERIFIED_VAL_METRICS["overall"]

    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("Precision (P)", f"{ov['precision']:.3f}")
    v2.metric("Recall (R)", f"{ov['recall']:.3f}")
    v3.metric("mAP50", f"{ov['map50']:.3f}")
    v4.metric("mAP50-95", f"{ov['map50_95']:.3f}")
    v5.metric("T4 Inference Speed", f"{ov['inference_ms']:.1f} ms")
    st.caption(
        f"Verified Tesla T4 Validation Timing: **{ov['preprocess_ms']:.1f} ms** preprocess • "
        f"**{ov['inference_ms']:.1f} ms** inference (~{1000.0 / ov['inference_ms']:.0f} FPS) • "
        f"**{ov['postprocess_ms']:.1f} ms** postprocess per image"
    )

    st.markdown("**Per-Class Validation Breakdown (32 Validation Images | 348 Ground-Truth Instances)**")
    df_val = pd.DataFrame(VERIFIED_VAL_METRICS["per_class"])
    st.dataframe(df_val, use_container_width=True, hide_index=True)

    st.info(
        "**Key Analytical Takeaway:** `Hoop` (**0.968** mAP50), `Player` (**0.886** mAP50), and `Ref` (**0.873** mAP50) "
        "achieved strong detection accuracy. `Ball` maintained high precision (**0.832**) but lower recall (**0.333**), "
        "which is an expected computer vision challenge caused by **small object size**, **motion blur**, and **class imbalance** "
        "(18 validation ball instances vs. 253 player instances)."
    )

    st.divider()
    st.subheader("Training Curves & Diagnostic Plots (`outputs/training_results/`)")

    results_plot = find_existing_plot(["results"])
    cm_norm_plot = find_existing_plot(["confusion_matrix_normalized", "confusion_matrix"])
    val_pred_plot = find_existing_plot(["val_batch0_pred"])

    if not any([results_plot, cm_norm_plot, val_pred_plot]):
        st.warning(
            "Extract your `courtvision_outputs.zip` plots (`results.svg`, `confusion_matrix_normalized.svg`, `val_batch0_pred.jpg`) "
            "into `outputs/training_results/` and refresh this page to view them here."
        )
    else:
        if results_plot:
            display_plot_file(results_plot, "Training & Validation Loss / Precision / Recall / mAP Curves (50 Epochs)")
        c_left, c_right = st.columns(2)
        with c_left:
            if cm_norm_plot:
                display_plot_file(cm_norm_plot, "Normalized Confusion Matrix (Validation Set)")
        with c_right:
            if val_pred_plot:
                display_plot_file(val_pred_plot, "Sample Validation Batch Predictions (best.pt)")

    st.divider()
    st.subheader("Dataset Attribution & Customization Summary")
    st.markdown(
        f"""
        - **Source Dataset:** [{PROJECT_INFO["dataset_source_name"]}]({PROJECT_INFO["dataset_source_url"]})
        - **License:** `{PROJECT_INFO["dataset_license"]}` (Educational use permitted)
        - **Customized Version:** `CourtVision-Basketball-Detection` — **398 total images** (`342` Train / `32` Valid / `24` Test), generated with a **3× training augmentation multiplier** from 170 base images.
        - **Class Curation:** Dropped 5 TV broadcast HUD overlay classes (`Period`, `Shot Clock`, `Team Name`, `Team Points`, `Time Remaining`) to retain the 4 physical court classes: `Ball`, `Hoop`, `Player`, `Ref`.
        """
    )
