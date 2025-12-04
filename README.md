# Meitei Mayek OCR (Kaggle Notebook Implementation)

This project implements an Optical Character Recognition (OCR) system for the **Meitei Mayek (Manipuri)** script using a **CRNN (Convolutional Recurrent Neural Network)** architecture.

The entire project logic—including data preparation, model training, and inference pipeline—is contained within a **single Kaggle Notebook**.

---

## 📂 Submission Contents

The provided Zip file contains:

- **`Meitei_OCR.ipynb`**: The main source code notebook
- **`checkpoints/`**:
  - `best_model.pt`: The trained model weights (achieved lowest validation loss)
  - `vocab_meitei.json`: The character mapping dictionary required for decoding predictions
- **`README.md`**: This document

---

## 🛠️ Environment & Prerequisites

To reproduce the results, the notebook is designed to run in a **Kaggle Notebook** environment.

### Critical Data Setup

Your dataset folder structure in Kaggle must match the code paths. Based on the current setup:

- **Input Directory**: `/kaggle/input/ocr_dataset(1)/` (or similar versioned name)
- **Sub-folders**:
  - Images: `/kaggle/input/ocr_dataset(1)/images/`
  - Labels: `/kaggle/input/ocr_dataset(1)/labels/`

### System Requirements

- **Platform**: Kaggle Notebooks
- **Accelerator**: GPU T4 x2 (Recommended)
- **Python**: 3.10+
- **Key Libraries**: PyTorch, OpenCV, NumPy, Pillow

---

## 🚀 How to Run the Code

Since the project is a single notebook, follow these steps:

### 1. Setup

1. Upload `Meitei_OCR.ipynb` to Kaggle
2. **Attach Dataset**: Add your uploaded dataset (ensure it contains `images` and `labels` folders)
3. **Verify Path**: If Kaggle mounts the dataset as `ocr-dataset-1` or `ocr_dataset(1)`, update the `IMAGES_DIR` and `LABELS_DIR` variables in the first code cell of the notebook to match exactly

### 2. Training (Sequential Execution)

Run the notebook cells in order. The notebook performs the following steps:

1. **Config**: Sets paths to `/kaggle/input/ocr_dataset(1)/images`
2. **Data Parsing**: Scans the folders and creates `train.txt` and `val.txt` manifests
3. **Model Training**: Trains the CRNN model for 5 epochs
4. **Saving**: Saves the best model to `/kaggle/working/models/best_model.pt`

### 3. Inference / Testing (Reproducibility)

To test the model without retraining:

1. Upload the provided `best_model.pt` and `vocab_meitei.json` to the notebook workspace
2. Update the `MODEL_PATH` variable in the **Inference Section** to point to these uploaded files
3. Run the **Prediction Cell**. It uses a Smart Pre-processing Pipeline (Auto-crop & Thresholding) to handle real-world screenshots

---

## 🏗️ Model Architecture

We utilize a **CRNN architecture** designed for variable-length sequence recognition:

- **Feature Extraction**: 7-Layer CNN (VGG-style) to extract visual strokes/features
- **Sequence Modeling**: Deep Bidirectional LSTM (256 units) to capture context from both directions
- **Decoding**: CTC (Connectionist Temporal Classification) Loss for alignment-free recognition

### Key Innovation

A custom pre-processing block using **OpenCV** (Otsu Thresholding + Contour Detection) was implemented to solve domain shift issues (e.g., zooming/padding differences in screenshots).

---

## 📈 Key Results

| Metric | Value |
|--------|-------|
| **Character Recognition Accuracy** | ~91.44% |
| **Validation Loss** | 0.09 |
| **Training Time** | ~5 Epochs on T4 GPU |

---

## 📝 Project Structure
```
Meitei_Mayek_OCR/
│
├── Meitei_OCR.ipynb          # Main notebook with complete pipeline
├── checkpoints/
│   ├── best_model.pt         # Trained model weights
│   └── vocab_meitei.json     # Character vocabulary
└── README.md                 # This file
```

---

## 🔧 Troubleshooting

### Common Issues

**Issue**: `FileNotFoundError: images folder not found`
- **Solution**: Verify dataset is properly attached in Kaggle and update `IMAGES_DIR` path

**Issue**: CUDA out of memory
- **Solution**: Reduce batch size in the training configuration cell

**Issue**: Poor prediction results
- **Solution**: Ensure you're using the provided `best_model.pt` and `vocab_meitei.json` files

---

## 📚 Dataset Requirements

The dataset should follow this structure:
```
ocr_dataset(1)/
├── images/
│   ├── image_001.png
│   ├── image_002.png
│   └── ...
└── labels/
    ├── image_001.txt
    ├── image_002.txt
    └── ...
```

Each `.txt` file in the `labels` folder should contain the ground truth text for the corresponding image.

---

## 🎯 Features

- ✅ End-to-end OCR pipeline in a single notebook
- ✅ CRNN architecture optimized for Meitei Mayek script
- ✅ Smart pre-processing for real-world images
- ✅ CTC loss for alignment-free training
- ✅ Checkpoint saving with best model selection
- ✅ Easy reproducibility on Kaggle platform

---

