# CourtVision: Real-Time Basketball Object Detection and Match Telemetry Using YOLOv8

**Caraga State University**  
College of Computing and Information Sciences (CCIS)  
CSU-Main Campus, Ampayon, Butuan City, Philippines  

**Course:** CSC 126 — Graphics and Visual Computing (1st Semester, 2026–2027)  
**Section:** `AIY1J1`  
**Instructor:** Ma'am Princess Beverly R. Ala-an  
**Submission Date:** December 20, 2026  

### Group Members
- **Valdehueza, Aldis S.**
- **Monter, Jiefhox G.**
- **Egay, Laurence Paul Jigger**

---

## 1. Introduction and Background

Sports analytics and automated video understanding rely heavily on computer vision to localize fast-moving players, equipment, and game officials in real time. In basketball, automatic detection of on-court entities (`Player`, `Ball`, `Hoop`, and `Ref`) provides the foundational visual perception layer for player counting, court-activity monitoring, highlight indexing, and broadcast-style graphical overlays.

Modern single-stage object detectors such as **YOLOv8 (You Only Look Once version 8)** perform bounding-box regression and multi-class classification in a single convolutional forward pass, making them well suited for time-sensitive video applications. Combined with digital image preprocessing, domain-targeted augmentation, and 2D computer graphics rendering (OpenCV alpha-blended telemetry overlays), an end-to-end visual computing pipeline can both perceive court activity and communicate results intuitively to human viewers.

This project, **CourtVision**, documents the design, dataset customization, training, quantitative evaluation, and real-world unseen media testing of a customized **YOLOv8n** basketball object detection system built for CSC 126.

---

## 2. Problem Statement and Objectives

### Problem Statement
Public broadcast basketball datasets frequently contain TV scoreboard overlay annotations (`Team Name`, `Team Points`, `Shot Clock`, `Period`, `Time Remaining`) that do not exist in raw, student-captured real-world court footage. Furthermore, deploying object detectors trained on professional indoor arena broadcasts onto local gym environments introduces lighting variation, motion blur, portrait framing, and visual domain shift.

### Objectives
1. Customize a publicly available basketball object detection dataset into a clean **YOLOv8** dataset focused exclusively on physical court entities (`Ball`, `Hoop`, `Player`, `Ref`) with domain-appropriate preprocessing and train-only augmentations.
2. Explore and verify the complete YOLOv8 directory hierarchy, `data.yaml` configuration, split distribution, class balance, and normalized bounding-box annotation format.
3. Select, justify, and train an appropriate YOLOv8 variant (**YOLOv8n**) for **50 epochs** on GPU hardware, evaluating **Precision, Recall, mAP50, mAP50-95, and Inference Speed** alongside labeled training graphs.
4. Build clean, modular training and inference Python scripts plus an interactive visual application (**CourtVision Studio**) featuring real-time 2D OpenCV graphics telemetry overlays.
5. Evaluate the final trained weights (`best.pt`) on **unseen student-captured basketball images and videos**, thoroughly analyzing confidence scores, threshold sensitivity, detection errors, and model limitations.

### Scope and Limitations
- **Scope:** Four physical on-court classes (`Ball`, `Hoop`, `Player`, `Ref`); still-image and video inference via CLI (`src/inference.py`) and interactive Streamlit web interface (`app/courtvision_app.py`).
- **Limitations:** Trained primarily on professional broadcast arena frames (`170` base images augmented to `398`); does not implement persistent multi-object ID tracking (e.g., ByteTrack) or shot-made classification; real-world performance is sensitive to small-object motion blur and local backboard domain shift (analyzed in Section 7).

---

## 3. Dataset Description and Source Attribution

### Official Dataset Attribution
- **Source Dataset Name:** Basketball Players Image Dataset (Roboflow Universe Projects)
- **Source URL:** https://universe.roboflow.com/roboflow-universe-projects/basketball-players-fy4c2/dataset/12
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — publicly available and permitted for educational use.
- **Customized Roboflow Project:** `Basketball Players - v1` (`CourtVision-Basketball-Detection`, exported in YOLOv8 format on December 20, 2026).

### Dataset Version Customization (Rubric Instruction #3)
Starting from `170` base images containing `9` raw classes, we created a customized dataset version (`v1`) with intentional modifications directly aligned to real-world camera deployment:

| Stage | Applied Operation | Exact Parameter | Justification for Basketball Detection |
| :--- | :--- | :--- | :--- |
| **Class Curation** | Drop 5 broadcast HUD classes | Retained `Ball`, `Hoop`, `Player`, `Ref`; removed `Period`, `Shot Clock`, `Team Name`, `Team Points`, `Time Remaining` | Real student-captured footage lacks TV broadcast overlays. Removing unused HUD classes concentrates model capacity on physical court entities and prevents false detections on wall signs or jersey text. |
| **Preprocessing** *(All splits)* | Auto-Orient | EXIF-orientation stripping | Ensures smartphone and broadcast frames enter training upright regardless of camera EXIF metadata. |
| **Preprocessing** *(All splits)* | Resize (Fit within) | `640×640` Fit within → output `640×360` | Preserves native `16:9` aspect ratio without squashing circular basketballs (`Ball`) or rims (`Hoop`) into distorted ovals. Pixel normalization (`[0,255] → [0,1]`) is handled automatically by YOLOv8's dataloader. |
| **Augmentation** *(Train split only, `3×`)* | Horizontal Flip | `50%` probability | Basketball courts are horizontally symmetric (left-to-right play mirrors validly). Vertical flip was deliberately omitted because inverted players/hoops do not occur in reality. |
| **Augmentation** *(Train split only, `3×`)* | Random Rotation | `-10°` to `+10°` | Simulates slight handheld smartphone tilt in student-captured clips. |
| **Augmentation** *(Train split only, `3×`)* | Brightness Adjustment | `-20%` to `+20%` | Bridges brightly lit professional arenas with dimmer or backlit local gymnasiums. |
| **Augmentation** *(Train split only, `3×`)* | Gaussian Blur | `0` to `1.5` pixels | Simulates motion blur from sprinting players and fast-moving basketballs. |

> **Data Integrity Safeguard:** All four augmentations were applied **exclusively to the training split**, keeping `valid` (`32` images) and `test` (`24` images) unaltered to prevent data leakage during evaluation.

---

## 4. YOLOv8 Dataset Structure Exploration (Rubric Instruction #4)

The exported YOLOv8 dataset (`dataset/`) follows Ultralytics' canonical directory structure and was programmatically verified using [scripts/inspect_dataset.py](../scripts/inspect_dataset.py):

```text
dataset/
├── data.yaml                # Split paths, nc: 4, and ordered class names
├── README.roboflow.txt      # Verbatim preprocessing & augmentation provenance
├── train/
│   ├── images/              # 342 training images (640x360; includes 6 background frames)
│   └── labels/              # 342 YOLO .txt label files (3,615 bounding boxes)
├── valid/
│   ├── images/              # 32 validation images (includes 1 background frame)
│   └── labels/              # 32 YOLO .txt label files (348 bounding boxes)
└── test/
    ├── images/              # 24 held-out test images
    └── labels/              # 24 YOLO .txt label files (274 bounding boxes)
```

### Configuration File (`dataset/data.yaml`)
```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 4
names: ['Ball', 'Hoop', 'Player', 'Ref']
```

### Split Ratios and Per-Class Annotation Balance

| Dataset Split | Images | Share (%) | Label Files | Bounding Boxes |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 342 | 85.9% | 342 | 3,615 |
| **Validation** | 32 | 8.0% | 32 | 348 |
| **Test** | 24 | 6.0% | 24 | 274 |
| **Total** | **398** | **100.0%** | **398** | **4,237** |

| Class ID | Class Name | Total Annotations | Share of All Boxes (%) |
| :---: | :--- | :---: | :---: |
| `0` | `Ball` | 295 | 7.0% |
| `1` | `Hoop` | 291 | 6.9% |
| `2` | `Player` | 2,962 | 69.9% |
| `3` | `Ref` | 689 | 16.3% |

*Compliance Note:* At **398 total images**, the customized dataset satisfies the rubric guideline of **300 to 5,000 images** while confirming `0` corrupt labels during Ultralytics dataset caching.

### YOLOv8 Bounding-Box Annotation Format
Each `.txt` file encodes one object per line using resolution-independent normalized coordinates (`[0.0, 1.0]`):
`class_id  x_center  y_center  width  height`

Verified example from `train/labels/Iowa_Nebraska-2023-03-06-college-men_mp4-100_jpg...txt`:
- `1 0.7406 0.5056 0.0281 0.0417` → Class `1` (`Hoop`), centered at `(74.1%, 50.6%)`, spanning `2.8% × 4.2%` of the frame.
- `2 0.7523 0.7542 0.0609 0.1722` → Class `2` (`Player`), centered at `(75.2%, 75.4%)`, spanning `6.1% × 17.2%` of the frame.

![Figure 1: Representative annotated YOLOv8 training samples generated by scripts/inspect_dataset.py, confirming class curation (unboxed TV scoreboard in bottom-left), background frames (top-center), and train augmentations.](../outputs/dataset_inspection/sample_annotations_grid.png)

*Figure 1: Representative annotated training samples (`outputs/dataset_inspection/sample_annotations_grid.png`). Notice that the TV scoreboard in the lower-left image contains zero bounding boxes, confirming successful removal of the 5 broadcast HUD classes.*

---

## 5. Methodology, System Architecture, and Implementation

### System Architecture Workflow
```text
Roboflow Source (170 imgs, 9 classes)
   │  Class Curation (4 classes) + Auto-Orient + Fit-within 640x640 + 3x Train Aug
   ▼
Customized YOLOv8 Dataset (398 imgs: 342 Train / 32 Valid / 24 Test)
   │  Transfer Learning on Google Colab Tesla T4 (YOLOv8n, 50 Epochs, batch=16)
   ▼
Trained Model (models/best.pt, Peak Fitness at Epoch 22)
   │  Inference + OpenCV 2D Graphics HUD Compositor (src/visualizer.py)
   ▼
Dual Deployment:
   ├── CLI Batch Pipeline (src/inference.py → Annotated Media + predictions_summary.csv)
   └── Interactive Web App (app/courtvision_app.py → Streamlit CourtVision Studio)
```

### Model Selection & Justification (`YOLOv8n`)
We selected **`YOLOv8n` (YOLOv8 Nano)** — `129` training layers (`73` fused inference layers, `3,133,436` parameters, `8.6` GFLOPs) initialized via transfer learning from COCO (`349/355` layers transferred; classification head adapted from `nc=80` to `nc=4`):
1. **Overfitting Prevention on Compact Data:** With `342` training images, high-capacity variants (`YOLOv8m/l/x`, 25M–68M parameters) tend to memorize training frames quickly. `YOLOv8n`'s compact parameter budget promotes cleaner generalization.
2. **Fast Reproducible Training:** Completed all **50 epochs** in **`252.43` seconds (~`4.21` minutes)** on Google Colab's free NVIDIA Tesla T4 GPU.
3. **Real-Time Inference Capability:** Achieves **`1.3 ms` per image** on Tesla T4 GPU and practical CPU inference (`~92–142 ms` per frame) on a standard student laptop without dedicated GPU hardware.

### Training Configuration & Technologies Used
- **Training Environment:** Google Colab (`Ultralytics 8.4.250`, `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `NVIDIA Tesla T4 15 GB`).
- **Local Deployment Environment:** Windows 11, `Python 3.12.10` (`.venv`), `ultralytics`, `opencv-python`, `streamlit`, `pandas`, `matplotlib`, `PyYAML`.
- **Hyperparameters:** `model="yolov8n.pt"`, `epochs=50`, `imgsz=640`, `batch=16`, `optimizer=auto` → `AdamW(lr=0.00125, momentum=0.9)`, Automatic Mixed Precision (`AMP=True`), `close_mosaic=10`.
- **2D Computer Graphics Implementation (`src/visualizer.py`):** Renders resolution-adaptive bounding boxes with broadcast-style corner brackets, automatic dark/light label text based on perceived BGR luminance (`0.114·B + 0.587·G + 0.299·R`), and a semi-transparent top telemetry strip composited via OpenCV alpha blending (`cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)`).

---

## 6. Training Results, Evaluation Metrics, and Graph Interpretation (Rubric Instructions #5 & #6)

### Convergence Progression (`outputs/training_results/results.csv`)
| Checkpoint | Elapsed Time | Train Box Loss | Train Cls Loss | Val Box Loss | Val Cls Loss | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Epoch 1** | 8.3 s | 1.924 | 3.692 | 1.662 | 2.740 | 0.687 | 0.272 | 0.267 | 0.134 |
| **Epoch 22 (`best.pt` peak)** | 113.5 s | 1.144 | 0.680 | 1.288 | 0.769 | 0.881 | 0.701 | **0.799** | **0.501** |
| **Epoch 50 (`last.pt`)** | 252.4 s | 0.842 | 0.468 | 1.285 | 0.709 | 0.907 | 0.738 | 0.767 | 0.479 |

*Why `best.pt` is Epoch 22:* Ultralytics evaluates a composite validation fitness score (`0.1 × mAP50 + 0.9 × mAP50-95`) after each epoch and saves the optimal checkpoint to `best.pt`. Validation classification loss decreased smoothly from `2.740` → `0.709` with no catastrophic divergence.

### Final Validation Results (`best.pt` on 32 Validation Images / 348 Instances)

| Class | Val Images | Instances | Precision (P) | Recall (R) | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | **32** | **348** | **0.880** | **0.702** | **0.799** | **0.504** |
| `Ball` | 18 | 18 | 0.832 | 0.333 | 0.469 | 0.239 |
| `Hoop` | 22 | 22 | 0.886 | 0.864 | **0.968** | **0.649** |
| `Player` | 31 | 253 | **0.915** | 0.810 | 0.886 | 0.547 |
| `Ref` | 28 | 55 | 0.888 | 0.800 | 0.873 | 0.582 |

### Verified Validation Inference Speed (Google Colab NVIDIA Tesla T4 GPU)
```text
Speed: 0.1ms preprocess, 1.3ms inference, 0.0ms loss, 0.5ms postprocess per image
```
- **Model Inference Latency:** **`1.3 ms`** per image (equivalent to **`~769 FPS`** raw model throughput on T4 GPU).
- **Total End-to-End Pipeline Latency:** **`1.9 ms`** (`0.1 + 1.3 + 0.5 ms`, or **`~526 FPS`**).

### Training Graphs and Diagnostic Visualizations

![Figure 2: YOLOv8n training and validation loss curves alongside Precision, Recall, mAP50, and mAP50-95 across 50 epochs.](../outputs/training_results/results.svg)

*Figure 2: Training and validation loss and accuracy curves across 50 epochs (`outputs/training_results/results.svg`).*

![Figure 3: Normalized confusion matrix on the 32-image validation split.](../outputs/training_results/confusion_matrix_normalized.svg)

*Figure 3: Normalized validation confusion matrix (`outputs/training_results/confusion_matrix_normalized.svg`).*

![Figure 4: Representative validation batch predictions produced by best.pt.](../outputs/training_results/val_batch0_pred.jpg)

*Figure 4: Validation batch prediction outputs using `best.pt` (`outputs/training_results/val_batch0_pred.jpg`).*

### Performance Interpretation
1. **Strong Overall Detection (`mAP50 = 0.799`, `Precision = 0.880`):** High overall precision indicates that when CourtVision predicts an object, it is accurate nearly 9 out of 10 times.
2. **High Accuracy on Distinct Court Structures & Humans:** `Hoop` (`0.968` mAP50), `Player` (`0.886`), and `Ref` (`0.873`) all exceed `0.80` recall and `0.87` mAP50, showing reliable localization across multi-player arena frames.
3. **Small-Object & Imbalance Bottleneck on `Ball` (`P = 0.832`, `R = 0.333`, `mAP50 = 0.469`):** While the detector rarely produces false `Ball` alarms (`83.2%` precision), it misses two-thirds of ground-truth basketballs during validation. This is explained by three compounding factors: (a) tiny pixel footprint relative to `640×360` frames, (b) frequent hand occlusion and motion blur, and (c) severe class imbalance (`18` validation / `295` total `Ball` boxes vs. `253` validation / `2,962` total `Player` boxes).

---

## 7. Testing on Unseen Student-Captured Media & Error Analysis (Rubric Instruction #7)

To verify real-world generalization outside the Roboflow dataset, our team captured original indoor gymnasium basketball media (`test_media/test_image1.png`, `test_media/test_video1.mp4`, and `test_media/test_video2.mp4`) and evaluated **`models/best.pt`** via both our **CourtVision Streamlit Studio** (`app/courtvision_app.py`) and our standalone CLI pipeline (`src/inference.py` → `outputs/unseen_predictions/predictions_summary.csv`).

### Quantitative Summary of Unseen Student-Captured Tests (Local CPU, `imgsz=640`, `iou=0.45`)

| Test Media (Student-Captured) | Conf. Threshold | Evaluation Interface | Detected Objects Summary | Avg. Confidence | Avg. Inference Speed (CPU) | Key Observation |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| `test_image1.png` *(Indoor Gym Still)* | `0.25` | Streamlit & CLI | `5` Players (`4` true: `83.0%–89.0%` + `1` wall FP: `42.1%`), `0` Ball, `0` Hoop, `0` Ref | `0.766` | `767.8 ms` *(cold CPU warmup)* | Borderline `42.1%` false positive on upper wall/backboard (`[225, 0, 590, 449]`). |
| `test_image1.png` *(Indoor Gym Still)* | `0.50` | Streamlit & CLI | **`4` clean Players** (`89.0%`, `85.6%`, `83.2%`, `83.0%`), `0` Ball, `0` Hoop, `0` Ref | **`0.852`** | `142.1 ms` (CLI) / `161.2 ms` (UI) | **Raising `conf` to `0.50` eliminated the false positive completely** while retaining all 4 unobstructed players. |
| `test_video1.mp4` *(241 frames, `540×960` portrait)* | `0.25` (UI) / `0.50` (CLI) | Streamlit / CLI | Peak `6` Players (`conf=0.25`); `598` Player, `3` Ball, `15` Ref total frame boxes (`conf=0.50`); `3.3%` ball visible frames (`conf=0.25`), `0.0%` Hoop | `0.737` (CLI) | `369.6 ms` (UI) / `92.5 ms` (`10.8 FPS` CLI) | Consistent player tracking through motion; missed opaque backboard hoop and blurred ball. |
| `test_video2.mp4` *(353 frames, `540×960` portrait)* | `0.50` | Streamlit & CLI | Peak `8` Players (`1,443` Player, `10` Ball, `35` Ref total frame boxes); `2.8%` ball visible frames; `0.0%` Hoop | `0.793` (CLI) | `150.5 ms` (`6.6 FPS` UI) / `98.3 ms` (`10.2 FPS` CLI) | Strong crowd/player detection; occasional `Ref` false positive on casual pickup-game attire. |

### Visual Prediction Evidence

![Figure 5: Unseen indoor gym photo (test_image1.png) comparing confidence thresholds 0.25 vs. 0.50.](../outputs/unseen_predictions/threshold_comparison_test_image1.png)

*Figure 5: Confidence threshold sensitivity on unseen student-captured photo `test_image1.png` (`outputs/unseen_predictions/threshold_comparison_test_image1.png`). At `conf=0.25` (left), a `42.1%` false-positive `Player` box appears over the upper wall/backboard; raising `conf` to `0.50` (right) removes it cleanly while preserving all four primary players (`0.83–0.89`).*

![Figure 6: Annotated keyframes extracted from unseen student-captured videos test_video1.mp4 and test_video2.mp4.](../outputs/unseen_predictions/video_keyframes_grid.png)

*Figure 6: Annotated keyframes from unseen portrait basketball videos (`test_video1.mp4` and `test_video2.mp4`) rendered with our OpenCV 2D CourtVision HUD (`conf=0.50`).*

### Error Analysis and Model Limitations
1. **Hoop Domain Shift (`0.968` Val mAP50 → `0.0%` Local Gym Detection):** Although `Hoop` was the highest-scoring validation class, it went undetected in our local gym media. Visual inspection of Figure 5 explains why: the Roboflow training set consists overwhelmingly of elevated NBA/NCAA broadcasts featuring **transparent clear glass/acrylic backboards**, whereas our local court uses an **opaque bright blue-painted wooden backboard** filmed from floor level in vertical (`540×960`) portrait orientation.
2. **Missed Basketballs & Backlighting (`2.8%–3.3%` Frame Visibility):** In Figure 5, the mid-air basketball directly below the rim is dark, heavily motion-blurred, and silhouetted right above a brightly overexposed open doorway. Combined with the training set's `7.0%` `Ball` class share, small fast-moving balls remain the hardest object to recall consistently.
3. **Inter-Player Occlusion:** In Figure 5, a fifth player standing directly behind jersey `#21` and jersey `#14` (only head and shoulders partially visible) was missed due to severe body occlusion—a standard limitation of single-frame 2D bounding-box detectors.
4. **Referee False Positives in Casual Attire:** In `test_video1.mp4` and `test_video2.mp4`, the model occasionally predicted `Ref` (`15` and `35` frame instances across 241 and 353 frames) on casually dressed players/bystanders whose shirt contrast partially resembled official uniforms.
5. **Hardware Latency Trade-Off (GPU vs. CPU):** While `YOLOv8n` achieved **`1.3 ms`** (`~769 FPS`) on Colab's Tesla T4 GPU, local laptop CPU inference averaged **`92.5–98.3 ms`** (`~10.2–10.8 FPS`) in CLI batch processing and **`150.5–369.6 ms`** (`~2.7–6.6 FPS`) inside Streamlit due to browser video encoding and UI overhead.

---

## 8. Conclusion and Recommendations

### Conclusion
**CourtVision** successfully fulfilled all CSC 126 Final Project objectives by delivering an end-to-end object detection and 2D graphical telemetry system. By thoughtfully curating the Roboflow Basketball Players dataset (`9 → 4` physical court classes, `398` images), training **YOLOv8n** for `50` epochs (`0.880` Precision, `0.702` Recall, `0.799` mAP50, `1.3 ms` T4 GPU inference), and deploying both clean standalone scripts and an interactive Streamlit Studio, our team demonstrated strong generalization on real-world basketball players (`83%–89%` confidence) while transparently diagnosing confidence thresholds, backlighting, occlusion, and domain shift on unseen local gym media.

### Recommendations for Future Improvement
1. **Local Court Domain Adaptation:** Collect and annotate `150–200` frames from local Philippine indoor/outdoor courts (opaque painted backboards, portrait phone angles, casual jerseys) and fine-tune `best.pt` to eliminate the hoop domain gap.
2. **High-Resolution Small-Object Detection:** Train with larger input resolution (`imgsz=960` or `1280`) or apply Slicing Aided Hyper Inference (SAHI) and ball-focused oversampling to substantially improve `Ball` recall.
3. **Edge-Device Acceleration:** Export `best.pt` to **ONNX Runtime** or **OpenVINO** for `2×–3×` faster real-time inference on CPU-only laptops.

---

## 9. References
1. Roboflow Universe Projects. *Basketball Players Image Dataset (Version 12)*. Available at: https://universe.roboflow.com/roboflow-universe-projects/basketball-players-fy4c2/dataset/12 (License: CC BY 4.0).
2. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8 Documentation*. Available at: https://docs.ultralytics.com
3. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools. Available at: https://opencv.org
4. Streamlit Inc. *Streamlit Documentation*. Available at: https://docs.streamlit.io
