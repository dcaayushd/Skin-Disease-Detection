# Architecture Documentation

## Project Overview

This project implements a deep learning system for skin disease detection from dermatoscopic images. The architecture follows a modular design with separate components for data processing, model definition, training, evaluation, and inference.

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Skin Disease Detection                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ Data Pipeline │ -> │ Models       │ -> │ Training     │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│         │                   │                   │             │
│         v                   v                   v             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ Evaluation   │ <- │ Inference    │ <- │ API / Demo   │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Data Pipeline (`src/data/`)

**Components:**
- `dataset.py`: Custom dataset classes for HAM10000, ISIC, and custom datasets
- `transforms.py`: Data augmentation and preprocessing
- `loader.py`: DataLoader utilities with stratified splitting

**Supported Classes:**
1. melanoma
2. melanocytic_nevus
3. basal_cell_carcinoma
4. actinic_keratosis
5. benign_keratosis
6. dermatofibroma
7. vascular_lesion

### 2. Models (`src/models/`)

**Custom CNN:**
```
Input (224x224x3)
    │
    ▼
Conv2D(3→32) → BN → ReLU → MaxPool
    │
    ▼
Conv2D(32→64) → BN → ReLU → MaxPool
    │
    ▼
Conv2D(64→128) → BN → ReLU → MaxPool
    │
    ▼
Conv2D(128→256) → BN → ReLU → MaxPool
    │
    ▼
Global Average Pooling
    │
    ▼
Dropout(0.5) → Dense(256) → ReLU → Dropout(0.3) → Dense(7 logits)
```

**Transfer Learning Models:**
- ResNet (18, 34, 50, 101, 152)
- EfficientNet (B0-B5)
- DenseNet (121, 169, 201)
- VGG (11, 13, 16, 19)
- MobileNetV3

**Ensemble:**
- Voting Ensemble
- Weighted Average Ensemble
- Stacking Ensemble

### 3. Training (`src/training/`)

**Features:**
- Gradient clipping
- Learning rate scheduling (8+ strategies)
- Early stopping
- Model checkpointing
- TensorBoard logging

### 4. Evaluation (`src/evaluation/`)

**Metrics:**
- Accuracy, Precision, Recall, F1 Score
- AUC-ROC, Cohen's Kappa
- Per-class metrics
- Healthcare metrics (Sensitivity, Specificity, PPV, NPV)

**Visualizations:**
- Confusion matrix
- ROC curves
- Precision-Recall curves
- Grad-CAM activation maps

### 5. Inference (`src/inference/`)

**Interfaces:**
- Python API (SkinDiseasePredictor)
- REST API (FastAPI)
- Gradio Demo

## Configuration

The active configuration lives in `configs/default.yaml`. It controls dataset paths, class order, model architecture, optimizer, scheduler, augmentation, and device selection.

## Usage Flow

1. **Prepare Data**: `python scripts/prepare_data.py --source /path/to/dataset --output data/processed`
2. **Train**: `scripts/train.py --config configs/default.yaml`
3. **Evaluate**: `scripts/evaluate.py --model models/checkpoints/best_model.pth`
4. **Predict**: `scripts/predict.py --model models/checkpoints/best_model.pth --image photo.jpg`
5. **API**: `uvicorn src.inference.api:app --port 8000`
6. **Demo**: `python scripts/predict.py --model models/checkpoints/best_model.pth --demo`
7. **Export**: `python scripts/export_model.py --model models/checkpoints/best_model.pth --output models/exports/model.ts`

## Dependencies

- PyTorch >= 2.0.0
- scikit-learn
- FastAPI
- Gradio
- OpenCV
- Matplotlib/Seaborn
