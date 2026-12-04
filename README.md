# Retinal Hemorrhage Detection & Localization

An interactive medical image analysis application built with **PyTorch** and **Streamlit** for automated detection and segmentation of retinal hemorrhages in fundus images using an **Attention U-Net** deep learning architecture.

> **Disclaimer:** This project is intended strictly for academic, educational, and research purposes. It is not a certified medical diagnostic tool.

---

## 🌟 Key Features

- **Attention U-Net Segmentation:** Deep learning model specifically designed for medical image segmentation to accurately localize retinal hemorrhages.
- **Preprocessing & Enhancement:** Automatic Field-Of-View (FOV) extraction and Contrast Limited Adaptive Histogram Equalization (CLAHE) for enhanced image contrast.
- **Interactive Thresholding:** Sidebar controls to dynamically adjust prediction confidence thresholds and minimum lesion size (in pixels).
- **Multi-View Visualizations:** Displays input fundus image, CLAHE enhanced image, probability heatmap, and detected lesion overlays.
- **Detailed Quantitative Reports:** Summarizes detected lesion counts, affected retinal area percentage, and detailed component metrics.

---

## 🛠️ Setup & Installation

### Prerequisites

- Python 3.8 or higher
- `pip` package manager

### 1. Clone the Repository

```bash
git clone https://github.com/Shashiranjan5776/retinal-hemorrhage-detection.git
cd retinal-hemorrhage-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Streamlit App

Launch the application locally using Streamlit:

```bash
streamlit run app.py
```

Once running, open your web browser at `http://localhost:8501`, upload a retinal fundus image (`.jpg`, `.png`, `.tif`), and inspect the detected hemorrhages.

---

## 📁 Repository Structure

- `app.py`: Streamlit web interface and visualization dashboard.
- `model_utils.py`: Preprocessing, Attention U-Net model definition, and inference logic.
- `requirements.txt`: Python package dependencies.
- `README.md`: Project documentation and setup instructions.
