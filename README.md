# CarboTrackr Data Processing & ML Pipeline

> **End-to-end ML pipeline for food recognition: data preprocessing, model training, and inference API.**

This repository contains the complete machine learning pipeline for **CarboTrackr** — a food recognition system that identifies ingredients and estimates nutritional values from food images. Built with PyTorch Lightning for training and FastAPI for inference.

---

## 🎯 Project Overview

CarboTrackr is a mobile health application designed to help users track carbohydrate consumption and manage diabetes. The computer vision component:

- **Identifies food dishes** via multi-label ingredient classification (209 classes)
- **Estimates nutritional values** (Calories, Fat, Carbs, Protein) via regression
- **Model:** EfficientNetV2-B0 backbone with dual prediction heads (via `timm` library)
- **Framework:** PyTorch Lightning + FastAPI

---

## 📁 Project Structure

```text
carbotrackr-data-proc/
│
├── 📂 api/                         # FastAPI Inference Server
│   ├── __init__.py
│   └── main.py                     # POST /predict/image endpoint
│
├── 📂 src/                         # Core ML Modules
│   ├── __init__.py
│   ├── model.py                    # CarboNet (Lightning Module)
│   └── dataset.py                  # Nutrition5kDataModule
│
├── 📂 configs/                     # Configuration Files
│   └── config.yaml                 # Training hyperparameters
│
├── 📂 processed_dataset/           # Processed Training Data
│   ├── aligned_metadata.csv        # Master CSV with paths & labels
│   ├── ingredient_labels.json      # Ingredient vocabulary (209 classes)
│   ├── dataset_statistics.md       # Data quality report
│   ├── overhead/
│   │   ├── rgb/                    # Primary training images
│   │   ├── depth_raw/
│   │   └── depth_color/
│   └── side_angles/
│       ├── camera_A/
│       ├── camera_B/
│       ├── camera_C/
│       └── camera_D/
│
├── 📂 archive/                     # Raw Nutrition5k Dataset
│   ├── dish_ingredients.csv
│   ├── dish_nutrition_values.csv
│   ├── ingredients_metadata.csv
│   └── imagery/
│
├── 📂 checkpoints/                 # Saved Model Weights (generated)
├── 📂 logs/                        # TensorBoard Logs (generated)
│
├── main.py                         # Data preprocessing pipeline
├── train.py                        # Model training script
├── pyproject.toml                  # Project config & dependencies (uv)
├── uv.lock                         # Locked dependencies
├── requirements.txt                # Pip requirements (alternative)
└── README.md
```

---

## 🏗️ Model Architecture (v2.0)

```
                    ┌────────────────────────┐
                    │   Input Image (224²)   │
                    └───────────┬────────────┘
                                │
                    ┌───────────▼────────────┐
                    │   EfficientNetV2-B0    │
                    │  (timm library - TF/   │
                    │   Keras architecture)  │
                    │      1280 features     │
                    │      ~5.9M params      │
                    └───────────┬────────────┘
                                │
              ┌─────────────────┼─────────────────┐
              │                                   │
    ┌─────────▼─────────┐            ┌────────────▼────────────┐
    │  Regressor Head   │            │   Classifier Head       │
    │  FC(1280→256→64→4)│            │  FC(1280→512→256→209)   │
    │   + SiLU + BN     │            │   + SiLU + BN + Dropout │
    └─────────┬─────────┘            └────────────┬────────────┘
              │                                   │
    ┌─────────▼─────────┐            ┌────────────▼────────────┐
    │   Nutrition (4)   │            │  Ingredients (209)      │
    │ [Cal, Fat, Carb,  │            │  [Focal Loss for        │
    │   Protein] - Z    │            │   class imbalance]      │
    │   Normalized      │            │                         │
    └───────────────────┘            └─────────────────────────┘
```

**v2.0 Key Changes:**
| Aspect | v1.0 (Old) | v2.0 (Current) | Rationale |
|--------|------------|----------------|-----------|
| Backbone | EfficientNetV2-S (21.5M) | EfficientNetV2-B0 (5.9M) | Thesis requirement + better for limited data |
| Input Size | 384×384 | 224×224 | Matches B0 native resolution |
| Classification Loss | BCEWithLogitsLoss | Focal Loss (α=0.25, γ=2.0) | Handles 209-class imbalance |
| Regression Loss | MSE | Huber Loss (δ=10.0) | Robust to nutrition outliers |
| Nutrition Targets | Raw values | Z-score normalized | Balanced gradient flow |
| Augmentation | Basic | MixUp + CoarseDropout | Small dataset regularization |

**Available Backbones (via `timm` library):**
| Model | Parameters | Input Size | Notes |
|-------|------------|------------|-------|
| `tf_efficientnetv2_b0` | 5.9M | 224×224 | **Current (thesis-aligned)** |
| `tf_efficientnetv2_b1` | 7.8M | 240×240 | Slightly larger |
| `tf_efficientnetv2_b2` | 9.1M | 260×260 | Balanced |
| `tf_efficientnetv2_s` | 21.5M | 384×384 | Legacy (v1.0) |

**Loss Functions:**
- Classification: `Focal Loss` (handles class imbalance)
- Regression: `Huber Loss` (robust to outliers)
- Combined: `Total = 1.0 × FocalLoss + 1.0 × HuberLoss`

**Metrics:**
- Classification: F1-Score (Macro)
- Regression: Mean Absolute Error (MAE)

---

## 🧠 Technical Development Journey

This section documents the iterative refinement process of the CarboNet model.

### Phase 1: Architecture Analysis

**Initial Issue:** The thesis specified EfficientNetV2-B0 (~7.1M parameters), but the codebase was using EfficientNetV2-S (~21.5M parameters) — approximately 3× overparameterized for the 2,628-sample dataset.

**Solution:** Switched from `torchvision` (lacks B0) to `timm` library with `tf_efficientnetv2_b0`.

### Phase 2: Loss Function Optimization

**Problem:** Extreme loss imbalance during training:
- Classification loss: ~0.011
- Regression loss: ~115.88 (10,000× larger!)

**Root Cause:** Raw nutrition values (calories: 100-1000) vs classification outputs (0-1 range).

**Solutions:**
1. **Z-Score Normalization** for nutrition targets
2. **Focal Loss** for 209-class multi-label imbalance
3. **Huber Loss** for regression robustness

### Phase 3: Regularization for Small Datasets

With only 2,102 training samples for 209 classes (~10 samples/class):

1. **MixUp Augmentation** (α=0.2) - Blends image/label pairs
2. **Label Smoothing** (ε=0.1) - Prevents overconfident predictions
3. **CoarseDropout** - CutOut-style masking
4. **Gradient Clipping** (1.0) - Training stability

---

## 📈 Hyperparameter Tuning History

This section tracks the evolution of hyperparameters across training versions.

### Target Metrics (Thesis Objectives)

| Metric | Target | Rationale |
|--------|--------|-----------|
| `val/f1_macro` | > 0.60 | 60% accuracy for 209 ingredients is excellent for photo-based recognition |
| `val/mae` | < 0.075 | ±150 kcal normalized, within FDA food labeling standards (20%) |
| `train/f1_macro` | > 0.85 | Confirms model has learned training set patterns |
| `val/loss` | < 0.30 | Stable convergence without wild fluctuations |
| `train/loss` | < 0.15 | Model has sufficient capacity to learn |

### Version 1.0 (Baseline)

**Configuration:**
| Parameter | Value |
|-----------|-------|
| Learning Rate | 1e-3 |
| Weight Decay | 1e-5 |
| Batch Size | 32 |
| Max Epochs | 100 |
| Gradient Clip | 1.0 |
| Classification Weight | 1.0 |
| Regression Weight | 1.0 |
| Dropout Rate | 0.2 |
| MixUp Alpha | 0.0 (disabled) |
| Label Smoothing | 0.0 (disabled) |
| Pos Weight | 10.0 |
| Focal Loss | ✓ |

**Results:** Model underfitting, classification head ignored due to regression dominance.

---

### Version 2.0 (Aggressive Classification)

**Key Changes:**
- 🔺 Classification Weight: 1.0 → **50.0** (force attention on ingredients)
- ✓ Focal Loss enabled

**Configuration:**
| Parameter | Value | Change |
|-----------|-------|--------|
| Learning Rate | 1e-3 | - |
| Weight Decay | 1e-5 | - |
| Max Epochs | 100 | - |
| Early Stopping | 20 | - |
| Gradient Clip | 1.0 | - |
| **Classification Weight** | **50.0** | 🔺 50× |
| Dropout Rate | 0.2 | - |
| MixUp Alpha | 0.0 | - |
| Label Smoothing | 0.0 | - |
| Pos Weight | 10.0 | - |

**Results (Epoch 60 - Early Stopped):**
| Metric | Value | vs Target |
|--------|-------|-----------|
| val/f1_macro | **0.563** | 🟡 Close (target: >0.60) |
| val/mae | 0.356 | 🔴 Too high (target: <0.075) |
| train/f1_macro | 0.843 | 🟡 Close (target: >0.85) |
| val/loss | 1.08-1.68 | 🔴 Unstable (target: <0.30) |
| test/f1_macro | 0.500 | - |
| test/mae | 0.316 | - |

**Issues Identified:**
1. ⚠️ **Regression instability** - val/loss spiked to 327 at some epochs
2. ⚠️ **High val/mae** - regression head undertrained due to aggressive classification weight
3. ⚠️ **No regularization** - MixUp and Label Smoothing disabled
4. ⚠️ **LR too high** - causing wild loss fluctuations

---

### Version 3.0 (Balanced & Regularized) ← **CURRENT**

**Key Changes:**
- 🔻 Learning Rate: 1e-3 → **3e-4** (stability)
- 🔺 Weight Decay: 1e-5 → **1e-4** (regularization)
- 🔻 Classification Weight: 50.0 → **20.0** (balanced)
- 🔺 Dropout Rate: 0.2 → **0.3** (reduce overfitting)
- ✓ MixUp Alpha: 0.0 → **0.2** (enabled)
- ✓ Label Smoothing: 0.0 → **0.1** (enabled)
- 🔻 Gradient Clip: 1.0 → **0.5** (tighter)
- 🔻 Pos Weight: 10.0 → **8.0** (less aggressive)
- 🔺 Max Epochs: 100 → **150** (longer training)
- 🔺 Early Stopping: 20 → **30** (more patience)

**Full Configuration:**
| Parameter | Value | Change from v2.0 |
|-----------|-------|------------------|
| **Learning Rate** | **3e-4** | 🔻 3.3× lower |
| **Weight Decay** | **1e-4** | 🔺 10× higher |
| Batch Size | 32 | - |
| **Max Epochs** | **150** | 🔺 +50 |
| **Early Stopping** | **30** | 🔺 +10 |
| **Gradient Clip** | **0.5** | 🔻 2× tighter |
| **Classification Weight** | **20.0** | 🔻 2.5× lower |
| Regression Weight | 1.0 | - |
| **Dropout Rate** | **0.3** | 🔺 +0.1 |
| **MixUp Alpha** | **0.2** | ✓ Enabled |
| **Label Smoothing** | **0.1** | ✓ Enabled |
| **Pos Weight** | **8.0** | 🔻 -2.0 |
| Focal Loss (γ) | 2.0 | - |

**Rationale for Changes:**

| Change | Problem Solved |
|--------|----------------|
| Lower LR (3e-4) | Eliminates val/loss spikes (was 1.08 → 327 → 1.68) |
| Higher Weight Decay | Better L2 regularization for small dataset |
| Balanced Cls Weight (20x) | Allows regression head to learn properly |
| Higher Dropout (0.3) | Reduces train/val F1 gap (0.84 vs 0.56) |
| MixUp (0.2) | Data augmentation for 2,628 samples |
| Label Smoothing (0.1) | Prevents overconfident predictions |
| Tighter Grad Clip (0.5) | Prevents gradient explosions |
| More Epochs (150) | Model was still improving at epoch 60 |

**Expected Results:**
| Metric | Target | Expected |
|--------|--------|----------|
| val/f1_macro | > 0.60 | ✓ Achievable |
| val/mae | < 0.075 | ✓ With stable regression |
| val/loss | < 0.30 | ✓ Stable convergence |
| Overfitting Gap | Minimal | ✓ With regularization |

**Status:** 🏃 Training in progress...

---

### Hyperparameter Summary Table

| Parameter | v1.0 | v2.0 | v3.0 (Current) |
|-----------|------|------|----------------|
| Learning Rate | 1e-3 | 1e-3 | **3e-4** |
| Weight Decay | 1e-5 | 1e-5 | **1e-4** |
| Max Epochs | 100 | 100 | **150** |
| Early Stopping | 20 | 20 | **30** |
| Gradient Clip | 1.0 | 1.0 | **0.5** |
| Cls Weight | 1.0 | 50.0 | **20.0** |
| Dropout | 0.2 | 0.2 | **0.3** |
| MixUp α | 0.0 | 0.0 | **0.2** |
| Label Smooth | 0.0 | 0.0 | **0.1** |
| Pos Weight | 10.0 | 10.0 | **8.0** |

---

### Training Results Comparison

| Metric | v2.0 (Best) | v3.0 (Target) |
|--------|-------------|---------------|
| val/f1_macro | 0.563 | > 0.60 |
| val/mae | 0.356 | < 0.075 |
| train/f1_macro | 0.843 | > 0.85 |
| val/loss | 1.08 | < 0.30 |
| test/f1_macro | 0.500 | > 0.55 |

---

### Training Results (v2.0)

| Metric | Epoch 0 | Best (Epoch 12) | Improvement |
|--------|---------|-----------------|-------------|
| Val Loss | 24.45 | 0.225 | **-99.1%** |
| Val MAE | 5.60 | 0.45 | **-92.0%** |
| Test Loss | - | 0.175 | - |
| Test MAE | - | 0.42 | - |

**Nutrition Statistics (Training Set):**
| Nutrient | Mean | Std |
|----------|------|-----|
| Calories | 273.7 | 227.1 |
| Fat (g) | 13.6 | 13.4 |
| Carbs (g) | 20.0 | 24.2 |
| Protein (g) | 20.1 | 21.2 |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **NVIDIA GPU** with CUDA 12.x (recommended)
- **[uv](https://docs.astral.sh/uv/)** package manager

### 1. Installation

```bash
# Clone repository
git clone https://github.com/ahleksu/carbotrackr-data-proc.git
cd carbotrackr-data-proc

# Install dependencies with uv (includes CUDA PyTorch)
uv sync
```

### 2. Data Preprocessing

Download the [Nutrition5k dataset](https://github.com/google-research-datasets/Nutrition5k) and extract to `archive/`, then run:

```bash
uv run python main.py
```

### 3. Train the Model

```bash
uv run python train.py
```

Or with custom config:

```bash
uv run python train.py --config configs/config.yaml
```

### 4. Start Inference API

```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 5. Monitor Training

```bash
uv run tensorboard --logdir=./logs
```

---

## ⚙️ Configuration

All hyperparameters are in [`configs/config.yaml`](configs/config.yaml):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model.backbone` | `tf_efficientnetv2_b0` | timm model name |
| `batch_size` | 32 | Training batch size |
| `learning_rate` | 3e-4 | Initial learning rate (v3.0) |
| `weight_decay` | 1e-4 | AdamW regularization (v3.0) |
| `max_epochs` | 150 | Maximum training epochs |
| `early_stopping_patience` | 30 | Epochs without improvement |
| `gradient_clip_val` | 0.5 | Gradient clipping threshold |
| `num_workers` | 4 | DataLoader workers |
| `precision` | 16-mixed | Mixed precision training |
| `loss_weights.classification` | 20.0 | Focal loss weight |
| `loss_weights.regression` | 1.0 | Huber loss weight |
| `model.dropout_rate` | 0.3 | Head dropout probability |
| `model.focal_gamma` | 2.0 | Focal loss focusing parameter |
| `model.label_smoothing` | 0.1 | Classification smoothing |
| `model.pos_weight` | 8.0 | Positive class weight |
| `augmentation.mixup_alpha` | 0.2 | MixUp augmentation strength |

---

## 📡 API Endpoints

### `POST /predict/image`

Predict ingredients and nutrition from a food image.

**Request:**
```bash
curl -X POST "http://localhost:8000/predict/image" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@food_image.jpg"
```

**Response:**
```json
{
  "dish": ["rice", "chicken", "broccoli"],
  "nutrition": {
    "calories": 350.5,
    "fat": 12.3,
    "carb": 45.2,
    "protein": 28.1
  },
  "confidence_scores": {
    "chicken": 0.92,
    "rice": 0.88,
    "broccoli": 0.76
  }
}
```

### `GET /health`

Health check endpoint for monitoring.

### `GET /ingredients`

List all 209 supported ingredient classes.

---

## 📊 Dataset Details

| Property | Value |
|----------|-------|
| **Source** | [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) |
| **Total Samples** | 2,628 (after validation) |
| **Train/Val/Test** | 80% / 10% / 10% (2102 / 263 / 263) |
| **Image Size** | 224×224 (native for EfficientNetV2-B0) |
| **Ingredient Classes** | 209 |
| **Nutrition Targets** | Calories, Fat, Carbs, Protein (Z-normalized) |

---

## 🖥️ Hardware Requirements

**Tested Configuration:**
- Intel Core i7 (11th Gen)
- 32GB RAM
- NVIDIA GeForce RTX 3060 Laptop GPU
- CUDA 12.4

**Optimizations:**
- Mixed precision training (FP16) for 2× memory savings
- Tensor Core utilization (`torch.set_float32_matmul_precision('medium')`)
- `pin_memory=True` for faster GPU transfers
- `num_workers=4` for parallel data loading
- Persistent workers to reduce startup overhead

---

## 📚 References

- Tan, M., & Le, Q. (2021). *EfficientNetV2: Smaller Models and Faster Training.* ICML.
- Thames, Q., et al. (2021). *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food.* CVPR.
- Lin, T.-Y., et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.
- Zhang, H., et al. (2018). *mixup: Beyond Empirical Risk Minimization.* ICLR.
- timm library: https://github.com/huggingface/pytorch-image-models

---

## 📄 License

This project is for educational and research purposes. The Nutrition5k dataset is provided by Google Research under its respective license.
