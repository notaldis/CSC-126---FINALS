# 🏀 CourtVision — Real-Time Basketball Object Detection Using YOLOv8

**CSC 126 — Graphics and Visual Computing (Final Project)**  
Caraga State University — College of Computing and Information Sciences (Section **AIY1J1**)  
Instructor: **Ma'am Princess Beverly R. Ala-an**

### Group Members
- **Valdehueza, Aldis S.**
- **Monter, Jiefhox G.**
- **Egay, Laurence Paul Jigger**

---

## 1. Project Overview
**CourtVision** is a computer vision and 2D graphics overlay system built with **YOLOv8n**, **OpenCV**, and **Streamlit** to detect four physical basketball court entities — **`Ball`**, **`Hoop`**, **`Player`**, and **`Ref`** — in images and video streams.

### Key Highlights
- **Intentional Class Curation:** Removed 5 TV broadcast scoreboard HUD classes (`Period`, `Shot Clock`, `Team Name`, `Team Points`, `Time Remaining`) from the source dataset so the model focuses exclusively on real-world on-court entities captured by student cameras.
- **Purposeful Preprocessing & Train-Only Augmentation:** Auto-orientation (EXIF stripping), aspect-preserving `640×640` Fit-within resizing (`640×360`), and `3×` training augmentation (`50%` horizontal flip, `±10°` rotation, `±20%` brightness, `0–1.5 px` Gaussian blur) expanded `170` base images to **`398` total images** (`4,237` bounding boxes).
- **Real-Time 2D Graphics HUD (`src/visualizer.py`):** OpenCV renderer drawing color-coded corner-bracket bounding boxes, contrast-aware confidence label pills, and an alpha-blended (`cv2.addWeighted`) live telemetry strip.
- **Interactive Evaluation Studio (`app/courtvision_app.py`):** Streamlit app featuring side-by-side image inspection, video analytics, live confidence & IoU threshold tuning, and embedded validation graphs.

---

## 2. Dataset Attribution & Composition
- **Source Dataset:** [Basketball Players Image Dataset (Roboflow Universe)](https://universe.roboflow.com/roboflow-universe-projects/basketball-players-fy4c2/dataset/12)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Customized Version:** `Basketball Players - v1` (`CourtVision-Basketball-Detection`)
- **Total Images:** **398 images** (`342` Train `[85.9%]` / `32` Valid `[8.0%]` / `24` Test `[6.0%]`) • **Resolution:** `640×360` (Fit within `640×640`)
- **Total Annotations (`4,237` boxes):** `Ball: 295 (7.0%)` | `Hoop: 291 (6.9%)` | `Player: 2,962 (69.9%)` | `Ref: 689 (16.3%)`

---

## 3. Verified Validation Results (`YOLOv8n`, 50 Epochs, Tesla T4 GPU)

- **Configuration:** `yolov8n.pt` (`73` fused layers, `3,133,436` parameters, `8.6` GFLOPs), `epochs=50`, `imgsz=640`, `batch=16`, `AdamW(lr=0.00125)` (~`4.21` min total on Colab Tesla T4).
- **Validation Speed (Tesla T4 GPU):** **`0.1 ms`** preprocess | **`1.3 ms`** inference (~`769 FPS`) | **`0.5 ms`** postprocess per image.

| Class | Val Images | Instances | Precision (P) | Recall (R) | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | **32** | **348** | **0.880** | **0.702** | **0.799** | **0.504** |
| `Ball` | 18 | 18 | 0.832 | 0.333 | 0.469 | 0.239 |
| `Hoop` | 22 | 22 | 0.886 | 0.864 | 0.968 | 0.649 |
| `Player` | 31 | 253 | 0.915 | 0.810 | 0.886 | 0.547 |
| `Ref` | 28 | 55 | 0.888 | 0.800 | 0.873 | 0.582 |

---

## 4. Unseen Student-Captured Media Testing Summary (`best.pt`, Local CPU)

- **Indoor Gym Still Image (`test_media/test_image1.png`):**
  - At `conf=0.25`: Detected `4` true `Player` boxes (`83.0%–89.0%`) + `1` false-positive `Player` (`42.1%`) on the upper wall/backboard.
  - At `conf=0.50`: Eliminated the false positive completely, retaining all `4` clean `Player` detections (`83.0%–89.0%`).
- **Student-Captured Video 1 (`test_media/test_video1.mp4`, 241 frames, `conf=0.25`):** Peak `6` players detected, `3.3%` ball visibility rate, `0.0%` hoop detection.
- **Student-Captured Video 2 (`test_media/test_video2.mp4`, 353 frames, `conf=0.50`):** Peak `8` players detected (plus `1` casual-attire `Ref` misclassification), `2.8%` ball visibility rate, `0.0%` hoop detection.
- **Identified Model Limitations:** Domain shift on local opaque painted backboards (vs. clear acrylic NBA backboards in training), fast-moving portrait ball blur + backlighting, and class imbalance (`295` Ball vs. `2,962` Player annotations).

---

## 5. Repository Structure

```text
CourtVision-CSC126/
├── README.md
├── requirements.txt
├── app/
│   └── courtvision_app.py                 # Interactive Streamlit CourtVision Studio UI
├── docs/
│   ├── CSC126_CourtVision_Documentation.md # Complete academic project report (exportable to PDF)
│   └── Video_Script_and_Defense_Guide.md   # ≤20-min YouTube walkthrough script + Instructor Q&A
├── notebooks/
│   └── CourtVision_Colab_Training.ipynb   # Executed Google Colab notebook (API key masked)
├── scripts/
│   └── inspect_dataset.py                 # YOLOv8 folder, data.yaml & sample grid inspector
├── src/
│   ├── config.py                          # Classes, colors, paths, and verified metrics
│   ├── visualizer.py                      # 2D OpenCV graphics bounding boxes & HUD renderer
│   ├── train.py                           # Standalone YOLOv8 training & validation script
│   └── inference.py                       # Standalone unseen image/video inference + CSV report
├── models/
│   └── best.pt                            # Final trained YOLOv8n weights
├── dataset/                               # Exported Roboflow YOLOv8 dataset (data.yaml + splits)
├── outputs/
│   ├── dataset_inspection/                # sample_annotations_grid.png
│   ├── training_results/                  # results.svg, results.csv, confusion_matrix*.svg, val_batch0_pred.jpg
│   └── unseen_predictions/                # Annotated test outputs & predictions_summary.csv
└── test_media/                            # Student-captured unseen basketball photos & videos
```

---

## 6. Quick Start

```bash
# 1. Create virtual environment (Python 3.10 - 3.12) and install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Inspect dataset structure & generate representative annotated grid
python scripts/inspect_dataset.py --dataset dataset

# 3. Train YOLOv8n (or run notebooks/CourtVision_Colab_Training.ipynb on Colab T4 GPU)
python src/train.py --data dataset/data.yaml --model yolov8n.pt --epochs 50 --batch 16

# 4. Run CLI inference on unseen student-captured media & export CSV report
python src/inference.py --weights models/best.pt --source test_media/ --conf 0.50

# 5. Launch the interactive CourtVision Studio web app
streamlit run app/courtvision_app.py
```
