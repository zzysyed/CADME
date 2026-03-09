# CADME

# 🩺 BreastCare AI — Early-Stage Breast Cancer Detection Using Deep Learning

An AI-powered mammogram analysis system built with CNNs and Explainable AI (Grad-CAM) to classify breast tissue as **Benign or Malignant**, designed to assist radiologists with faster, more transparent diagnostic support.

> Academic project submitted in partial fulfillment of the Bachelor of Engineering in Artificial Intelligence & Machine Learning — Visvesvaraya Technological University, 2025–26.

---

## 📌 Overview

Manual interpretation of mammograms is time-consuming, subjective, and prone to inter-observer variability — especially in early-stage or low-contrast cases. **BreastCare AI** addresses this by combining a custom-trained CNN with Grad-CAM explainability and a Streamlit-based web interface to deliver interpretable, confidence-aware diagnostic outputs.

The system doesn't just predict — it *shows you why* through heatmap overlays, downloadable PDF reports, and optional voice output.

---

## ✨ Key Features

- **CNN-Based Classification** — Classifies mammograms as Benign or Malignant with 93.5% accuracy
- **Grad-CAM Explainability** — Heatmap overlays highlight the exact regions that influenced the model's decision
- **Confidence Scoring** — Probability-based output for transparent risk assessment
- **PDF Diagnostic Reports** — Auto-generated reports with predictions, heatmaps, and interpretation summaries
- **Voice Output** — Offline text-to-speech (pyttsx3) for accessibility
- **Streamlit Interface** — Intuitive browser-based UI requiring no technical knowledge to operate

---

## 🧠 How It Works

```
Mammogram Upload (PNG/JPG)
        ↓
Image Preprocessing (resize 224×224, normalize, augment)
        ↓
CNN Feature Extraction (Conv + BatchNorm + MaxPool layers)
        ↓
Binary Classification (Sigmoid → Benign / Malignant)
        ↓
Confidence Scoring + Grad-CAM Heatmap Generation
        ↓
Streamlit Display + PDF Report + Voice Output
```

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Classification Accuracy | **93.5%** |
| Misclassification Rate | 6.5% |
| Dataset Size | ~7,500+ images |
| Inference Speed | < 3 seconds per image |

Grad-CAM heatmaps were validated qualitatively — in most malignant cases, model activations corresponded closely with clinically relevant lesion regions (masses, calcifications, tissue distortion).

---

## 🗂️ Project Structure

```
BreastCareAI/
│
├── app.py                              # Main Streamlit application
├── experiments/
│   └── cancer_cnn_model_rebuilt.keras  # Trained CNN model
│
├── visualization/
│   └── gradcam.py                      # Grad-CAM heatmap generation
│
├── report_utils.py                     # PDF report generation (ReportLab)
│
├── data/                               # Dataset directory (not included)
│   ├── train/
│   ├── val/
│   └── test/
│
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Tool / Library |
|-----------|----------------|
| Language | Python 3.8+ |
| Deep Learning | TensorFlow / Keras |
| Explainability | Grad-CAM (custom implementation) |
| Frontend | Streamlit 1.10+ |
| Image Processing | OpenCV, NumPy |
| Visualization | Matplotlib |
| Report Generation | ReportLab |
| Voice Output | pyttsx3 |
| Data Handling | Pandas, Scikit-learn |

---

## 📁 Dataset

The model was trained on the **AISSLab Breast Cancer Dataset** with additional reference from:

- [CBIS-DDSM](https://wiki.cancerimagingarchive.net/display/Public/CBIS-DDSM) — Curated Breast Imaging Subset of DDSM
- [INbreast](https://www.kaggle.com/datasets/martholi/inbreast) — Full-field digital mammography dataset

> ⚠️ Dataset files are not included in this repository. Download from the respective sources and organize into `data/train/`, `data/val/`, and `data/test/` with class subfolders (`benign/`, `malignant/`).

---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the App

```bash
streamlit run app.py
```

### 3. Usage

1. Upload a mammogram image (PNG / JPG / JPEG)
2. Click **Analyze Image**
3. View prediction label, confidence score, and Grad-CAM heatmap
4. Download the PDF diagnostic report

---

## 🔬 Model Architecture

The CNN consists of:
- Multiple **Conv2D + BatchNormalization + ReLU** blocks for hierarchical feature learning
- **MaxPooling** layers for spatial downsampling
- **Dropout** layers for regularization
- **Dense (Fully Connected)** layers for classification
- **Sigmoid** output for binary classification

**Loss Function:** Binary Cross-Entropy  
**Optimizer:** Adam  
**Class Imbalance:** Handled via class-weighted training

---

## 👥 Team

| Name | USN |
|------|-----|
| Syeda Uzma Fathima | 1AM22AI052 |
| Athish Prajwal G.R | 1AM22AI006 |
| Ruqhiya Banu | 1AM22AI044 |
| Irfan Ahmed | 1AM22AI016 |

**Guide:** Prof. Sharda, Assistant Professor, Dept. of AIML  
**Institution:** AMC Engineering College, Bengaluru — Dept. of Artificial Intelligence & Machine Learning

---

## ⚠️ Disclaimer

This system is developed for **academic and research purposes only**. It is not a certified medical device and does not replace professional radiological diagnosis. All predictions should be reviewed by a qualified healthcare professional.

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
