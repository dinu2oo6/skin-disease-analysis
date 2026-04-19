# Skin Disease Detection AI

An AI-powered web application that detects skin diseases from images using Deep Learning (Transfer Learning with EfficientNetB0). Supports multi-language output in English, Hindi, Telugu, Tamil, and Marathi, with downloadable PDF reports in English, Hindi, and Telugu.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Disease Classes](#disease-classes)
3. [Project Structure](#project-structure)
4. [Complete Architecture](#complete-architecture)
5. [Training Pipeline](#training-pipeline)
6. [Inference Pipeline](#inference-pipeline)
7. [Translation System](#translation-system)
8. [Multilingual PDF Download](#multilingual-pdf-download)
9. [Evaluation Results](#evaluation-results)
10. [Requirements](#requirements)
11. [Commands to Run](#commands-to-run)

---

## Project Overview

This project uses **Transfer Learning** with EfficientNetB0 as the backbone CNN, fine-tuned on a custom skin disease dataset of ~2,400 images across 6 classes. The trained model is served through a Flask web application where users can upload skin images and receive a diagnosis with severity assessment, medical recommendations, and a downloadable PDF report — all in their preferred language.

---

## Disease Classes

| Class | Severity Multiplier | Urgency |
|---|---|---|
| Milia | 0.5 | 30 days (routine) |
| Keratosis | 0.6 | 21 days |
| Acne | 0.7 | 14 days |
| Eczema | 0.8 | 7 days |
| Rosacea | 0.9 | 10 days |
| Carcinoma | 1.5 | IMMEDIATE (emergency) |

---

## Project Structure

```
skin-disease-detection/
│
├── dataset/                        # Training images (6 class folders)
│   ├── Acne/                       # ~400 images
│   ├── Carcinoma/                  # ~400 images
│   ├── Eczema/                     # ~400 images
│   ├── Keratosis/                  # ~400 images
│   ├── Milia/                      # ~400 images
│   └── Rosacea/                    # ~400 images
│
├── models/
│   ├── best_model.h5               # Best checkpoint (highest val_accuracy)
│   ├── skin_model.h5               # Final epoch model
│   └── model_info.json             # Accuracy, classes, image size metadata
│
├── static/
│   ├── css/style.css               # Frontend styling
│   └── js/main.js                  # Frontend logic (predict, PDF download)
│
├── templates/
│   └── index.html                  # Main web UI
│
├── training_logs/
│   └── training_history.png        # Accuracy/Loss curves (both phases)
│
├── train_model.py                  # Model training script
├── app.py                          # Flask web server + API
├── translation_loader.py           # Multi-language translation engine
├── translations.csv                # All translations (6 languages x all content)
└── requirements.txt                # Python dependencies
```

---

## Complete Architecture

### Model Type
> Transfer Learning — EfficientNetB0 backbone + Custom Classification Head

### Input
> RGB skin image resized to **224 × 224 × 3**, preprocessed using EfficientNet's `preprocess_input` (scales pixel values to the range [-1, 1])

---

### Layer-by-Layer Architecture

```
INPUT
  └── (224, 224, 3)  — RGB image
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│              BACKBONE: EfficientNetB0                           │
│              Pre-trained on ImageNet (1.2M images)             │
│                                                                 │
│  Stem Conv     3×3, stride=2        → (112, 112, 32)           │
│  MBConv1  ×1   3×3, expand=1       → (112, 112, 16)           │
│  MBConv6  ×2   3×3, expand=6       → (56,  56,  24)           │
│  MBConv6  ×2   5×5, expand=6       → (28,  28,  40)           │
│  MBConv6  ×3   3×3, expand=6       → (14,  14,  80)           │
│  MBConv6  ×3   5×5, expand=6       → (14,  14, 112)           │
│  MBConv6  ×4   5×5, expand=6       → (7,   7,  192)           │
│  MBConv6  ×1   3×3, expand=6       → (7,   7,  320)           │
│  Top Conv      1×1                  → (7,   7, 1280)           │
│                                                                 │
│  MBConv = Mobile Inverted Bottleneck Convolution                │
│  Each MBConv block includes: Depthwise Conv + Squeeze-Excite   │
└─────────────────────────────────────────────────────────────────┘
          │
          ▼ Feature Map: (7, 7, 1280)
          │
┌─────────────────────────────────────────────────────────────────┐
│              CUSTOM CLASSIFICATION HEAD                         │
│                                                                 │
│  GlobalAveragePooling2D  → (1280,)   compress spatial dims      │
│  BatchNormalization      → (1280,)   stabilize activations      │
│  Dense(256, ReLU)        → (256,)                              │
│  Dropout(0.4)            → (256,)    drop 40% neurons          │
│  Dense(128, ReLU)        → (128,)                              │
│  Dropout(0.3)            → (128,)    drop 30% neurons          │
│  Dense(6, Softmax)       → (6,)      one prob per class        │
└─────────────────────────────────────────────────────────────────┘
          │
          ▼
OUTPUT: [Acne, Carcinoma, Eczema, Keratosis, Milia, Rosacea]
         Probability distribution summing to 1.0
```

---

### Parameter Count

| Component | Parameters |
|---|---|
| EfficientNetB0 Backbone | ~4,049,571 |
| Custom Classification Head | ~360,838 |
| **Total** | **~4,410,409** |

---

## Training Pipeline

### Dataset Preparation

```
dataset/
  ├── Acne/       (~400 images)
  ├── Carcinoma/  (~400 images)
  ...
          │
          ▼
ImageDataGenerator
  ├── 80% → Training Set   (~1,917 images)
  └── 20% → Validation Set (~480 images)
```

### Data Augmentation (Training only)

| Technique | Value | Purpose |
|---|---|---|
| Rotation | ±30° | Handle tilted photos |
| Width Shift | ±20% | Handle off-center images |
| Height Shift | ±20% | Handle off-center images |
| Zoom | ±20% | Handle close/far shots |
| Horizontal Flip | Yes | Mirror variations |
| Brightness | [0.8 – 1.2] | Handle lighting differences |
| Shear | 10% | Handle angle distortions |
| Preprocessing | EfficientNet preprocess_input | Normalize to [-1, 1] |

---

### 2-Phase Training Strategy

```
PHASE 1 — Train Classifier Head Only (15 epochs)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  EfficientNetB0 backbone  →  FROZEN (weights locked)
  Custom head              →  TRAINABLE

  Optimizer : Adam (learning_rate = 0.001)
  Loss      : Categorical Cross-Entropy
  Metric    : Accuracy

  Reason: Let the classification head learn skin disease patterns
          without disturbing the pre-trained backbone features.


PHASE 2 — Fine-Tune Top Layers (35 epochs)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Bottom layers of EfficientNetB0  →  FROZEN
  Top 30 layers of EfficientNetB0  →  UNFROZEN
  Custom head                      →  TRAINABLE

  Optimizer : Adam (learning_rate = 0.0001)   ← 10x lower LR
  Loss      : Categorical Cross-Entropy
  Metric    : Accuracy

  Reason: Fine-tune high-level visual features specifically for
          skin disease textures at a very low learning rate to
          avoid catastrophic forgetting of ImageNet knowledge.
```

### Callbacks

| Callback | Configuration | Purpose |
|---|---|---|
| EarlyStopping | patience=5 (P1), patience=8 (P2) | Stop when no improvement |
| ModelCheckpoint | monitor=val_accuracy | Save best model automatically |
| ReduceLROnPlateau | factor=0.5, patience=3 | Halve LR when stuck |
| Class Weights | Auto-computed | Handle class imbalance |

---

## Inference Pipeline

When a user uploads an image through the web app:

```
User Uploads Image (JPG / PNG / GIF)
          │
          ▼
Flask /api/predict (POST request)
          │
          ▼
Image Preprocessing
  ├── Resize to 224×224
  ├── Convert to NumPy array
  └── Apply EfficientNet preprocess_input → [-1, 1] range
          │
          ▼
Test-Time Augmentation (TTA × 5 passes)
  ├── Original image
  ├── Horizontally flipped
  ├── Brightness 0.9 (slightly darker)
  ├── Brightness 1.1 (slightly brighter)
  └── Flipped + brightness variation
          │
          ▼
Average 5 predictions → Final probability array [6 values]
          │
          ▼
np.argmax → Predicted Disease Class
np.argsort → Top 3 Predictions with confidence %
          │
          ▼
Severity Engine
  confidence × disease_severity_multiplier
  → Mild / Moderate / Severe / Critical
          │
          ▼
Disease Database Lookup
  → Description, Home Care, Medication, Consultation advice
          │
          ▼
Translation Engine (if language ≠ English)
  → Translate all content via translations.csv
          │
          ▼
JSON Response → Web UI displays results
          │
          ▼ (optional)
PDF Report Generation (ReportLab)
  → Downloadable medical report
```

---

## Translation System

The app supports 5 languages for the UI. All UI labels are served via `/api/translations`.

| Language | Code |
|---|---|
| English | en |
| Hindi | hi |
| Telugu | te |
| Tamil | ta |
| Marathi | mr |

**How it works:**
- Medical content (descriptions, home care, medication, consultation) is authored in English as the base in `app.py`
- For Hindi and Telugu, accurate hardcoded translations are maintained directly in `app.py` inside `MEDICAL_TRANSLATIONS` — covering all 6 disease classes with full descriptions, home care, medication, and consultation text
- The frontend UI labels are served separately via `/api/translations`

---

## Multilingual PDF Download

Users can download the diagnosis report as a PDF in any of 3 languages, independent of the UI language selected.

### Supported Download Languages

| Language | Script | Font Used |
|---|---|---|
| English | Latin | Helvetica (built-in) |
| Hindi (हिंदी) | Devanagari | Arial Unicode (system font) |
| Telugu (తెలుగు) | Telugu | Arial Unicode (system font) |

### How to Use

After an image is analyzed, three pill buttons appear above the **Download Report** button:

```
Download in: [ English ]  [ हिंदी ]  [ తెలుగు ]
```

1. Click the language pill for your desired download language
2. Click **Download Report**
3. A PDF is generated with all content — title, labels, disease name, severity, urgency, medical recommendations, and disclaimer — fully in the selected language

### Technical Details

- **Font**: `Arial Unicode.ttf` (ships with macOS at `/System/Library/Fonts/Supplemental/`) is registered with ReportLab to render Devanagari and Telugu scripts correctly in PDFs
- **Translations**: Medical content for Hindi and Telugu is sourced from `MEDICAL_TRANSLATIONS` in `app.py` — accurate, professionally written translations for all 6 diseases
- **Labels**: PDF section headers (e.g. "Detected Disease", "Medical Recommendation", "Disclaimer") are also translated into Hindi/Telugu via `PDF_LABELS` in `app.py`
- **Filename**: Downloaded files are named `skin_disease_report_hindi_YYYYMMDD_HHMMSS.pdf` or `skin_disease_report_telugu_...` for easy identification

---

## Evaluation Results

| Metric | Value |
|---|---|
| **Validation Accuracy** | **93.25%** |
| **Validation Loss** | **0.2425** |
| Base Model | EfficientNetB0 (ImageNet) |
| Total Dataset | ~2,391 images |
| Training Images | ~1,917 (80%) |
| Validation Images | ~480 (20%) |

### Comparison: Before vs After

| Metric | Custom CNN (Before) | EfficientNetB0 (After) |
|---|---|---|
| Validation Accuracy | 26.37% | **93.25%** |
| Validation Loss | 1.747 | **0.2425** |
| Image Size | 128×128 | 224×224 |
| Epochs | 3 | 15 + 35 (2 phases) |
| Parameters | ~3.5M (scratch) | ~4.4M (pre-trained) |

---

## Requirements

```
Flask==2.3.3
TensorFlow==2.13.0  (or tensorflow-macos for Apple Silicon)
OpenCV-Python==4.8.0.74
NumPy==1.24.3
Pillow==10.0.0
reportlab==4.0.7
python-dotenv==1.0.0
Werkzeug==2.3.7
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
translate==3.6.1
pandas
```

---

## Commands to Run

### Step 1 — Setup Environment

**Using Conda (recommended):**
```bash
conda create -n skin-disease python=3.11 -y
conda activate skin-disease
pip install tensorflow flask reportlab pillow numpy matplotlib scikit-learn translate pandas
```

**On Apple Silicon Mac (M1/M2/M3/M4/M5):**
```bash
pip install tensorflow-macos tensorflow-metal flask reportlab pillow numpy matplotlib scikit-learn translate pandas
```

---

### Step 2 — Train the Model

```bash
cd /path/to/skin-disease-detection
conda run -n skin-disease python train_model.py
```

> Training takes approximately **20–40 minutes**.
> Two model files will be saved:
> - `models/best_model.h5` — best validation accuracy checkpoint
> - `models/skin_model.h5` — final epoch model
> - `models/model_info.json` — metadata (accuracy, classes, image size)
> - `training_logs/training_history.png` — accuracy/loss curves

---

### Step 3 — Run the Web Application

```bash
conda run -n skin-disease python app.py
```

Then open your browser and go to:
```
http://127.0.0.1:5001
```

---

### Step 4 — Using the App

1. Open `http://127.0.0.1:5001` in your browser
2. Select your preferred language from the top-right dropdown
3. Upload a skin disease image (JPG / PNG / GIF)
4. Click **Analyze Image**
5. View the predicted disease, confidence score, severity, and medical recommendations
6. Select a download language — **English**, **हिंदी**, or **తెలుగు** — using the pill buttons
7. Click **Download Report** to get a fully translated PDF report

---

### Stopping the Server

```bash
Ctrl + C
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras |
| Base Model | EfficientNetB0 (ImageNet) |
| Web Framework | Flask |
| PDF Generation | ReportLab |
| Image Processing | Pillow, NumPy |
| Translation | CSV-based lookup (pandas) |
| Frontend | HTML, CSS, JavaScript |

---

## Disclaimer

> This AI system is for **informational and educational purposes only**.
> It is not a substitute for professional medical diagnosis or treatment.
> Always consult a licensed dermatologist or healthcare professional for proper medical advice.
