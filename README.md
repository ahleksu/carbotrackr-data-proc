# CarboTrackr ML Pipeline v4.0 (Production)

> **Production-ready ML pipeline for food recognition: data preprocessing, model training, and inference API.**

A computer vision system that identifies food ingredients and estimates nutritional values from food images. Built with PyTorch Lightning for scalable training and FastAPI for production inference.

---

## 🎯 Project Overview

CarboTrackr is a mobile health application designed to help users track carbohydrate consumption and manage diabetes. The computer vision component:

- **Identifies food dishes** via multi-label ingredient classification (209 classes)
- **Estimates nutritional values** (Calories, Fat, Carbs, Protein) via regression
- **Model:** EfficientNetV2-B0 backbone with dual prediction heads (via `timm` library)
- **Architecture:** Decoupled models (v4.0) - Separate classifier and regressor for optimal training
- **Framework:** PyTorch Lightning + FastAPI

---

## 📁 Project Structure

```text
carbotrackr-data-proc/
│
├── 📂 src/                         # Core ML Modules (Production)
│   ├── __init__.py                 # Package exports
│   ├── model.py                    # CarboNetClassifier, CarboNetRegressor, CarboNet
│   ├── dataset.py                  # Nutrition5k DataModule
│   ├── augmentation.py             # Production Albumentations pipelines
│   ├── train.py                    # Production training entrypoint ⭐
│   └── 📂 utils/                   # Utilities
│       ├── __init__.py
│       └── logger.py               # TextLoggingCallback, dual console/file logging
│
├── 📂 api/                         # FastAPI Inference Server
│   ├── __init__.py
│   └── main.py                     # POST /predict/image endpoint
│
├── 📂 configs/                     # Configuration Files
│   └── config.yaml                 # Training hyperparameters (v4.0)
│
├── 📂 runs/                        # Experiment Tracking (Generated)
│   └── {YYYY-MM-DD}_{HH-MM-SS}_{MODE}/
│       ├── checkpoints/            # Model checkpoints
│       ├── logs/                   # Training logs + TensorBoard
│       └── config.yaml             # Config snapshot
│
├── 📂 processed_dataset/           # Processed Training Data
│   ├── aligned_metadata.csv        # Master CSV with paths & labels
│   ├── ingredient_labels.json      # Ingredient vocabulary (209 classes)
│   └── overhead/rgb/               # Training images
│
├── 📂 checkpoints/                 # Legacy checkpoints
├── 📂 logs/                        # Legacy logs
│
├── main.py                         # Data preprocessing pipeline
├── train.py                        # Legacy training script
├── pyproject.toml                  # Project dependencies (uv)
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- NVIDIA GPU with CUDA support (recommended)
- [uv](https://github.com/astral-sh/uv) package manager

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/carbotrackr-data-proc.git
cd carbotrackr-data-proc

# Install dependencies with uv
uv sync
```

### Training

```bash
# Train classification model (ingredients)
uv run python src/train.py --mode classification

# Train regression model (nutrition)
uv run python src/train.py --mode regression

# Train combined model (legacy multi-task)
uv run python src/train.py --mode combined

# Custom configuration
uv run python src/train.py --config configs/custom.yaml --mode classification
```

### Monitor Training

```bash
# TensorBoard
tensorboard --logdir runs/{your-run}/logs/tensorboard

# View training logs
cat runs/{your-run}/logs/training.log
```

---

## 🏗️ Architecture (v4.0 - Decoupled)

### Why Decoupled Models?

The previous multi-task architecture suffered from the **"Regression Bully" problem** — the regression loss dominated the shared backbone's gradients. Solution: Train two separate models with independent backbones.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    DECOUPLED ARCHITECTURE (v4.0)                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   ┌─────────────────────────┐    ┌─────────────────────────┐           │
│   │   CLASSIFIER MODEL      │    │   REGRESSOR MODEL       │           │
│   │   (Ingredients)         │    │   (Nutrition)           │           │
│   ├─────────────────────────┤    ├─────────────────────────┤           │
│   │                         │    │                         │           │
│   │   ┌─────────────────┐   │    │   ┌─────────────────┐   │           │
│   │   │ Input (224×224) │   │    │   │ Input (224×224) │   │           │
│   │   └────────┬────────┘   │    │   └────────┬────────┘   │           │
│   │            ▼            │    │            ▼            │           │
│   │   ┌─────────────────┐   │    │   ┌─────────────────┐   │           │
│   │   │ EfficientNetV2  │   │    │   │ EfficientNetV2  │   │           │
│   │   │    B0 (7.1M)    │   │    │   │    B0 (7.1M)    │   │           │
│   │   └────────┬────────┘   │    │   └────────┬────────┘   │           │
│   │            ▼            │    │            ▼            │           │
│   │   ┌─────────────────┐   │    │   ┌─────────────────┐   │           │
│   │   │ Classifier Head │   │    │   │ Regressor Head  │   │           │
│   │   │   512→256→209   │   │    │   │   256→64→4      │   │           │
│   │   └────────┬────────┘   │    │   └────────┬────────┘   │           │
│   │            ▼            │    │            ▼            │           │
│   │   ┌─────────────────┐   │    │   ┌─────────────────┐   │           │
│   │   │ Sigmoid (Multi- │   │    │   │ Linear (Cont.)  │   │           │
│   │   │ Label Probs)    │   │    │   │ Cal/Fat/Carb/P  │   │           │
│   │   └─────────────────┘   │    │   └─────────────────┘   │           │
│   │                         │    │                         │           │
│   │   Loss: Focal Loss      │    │   Loss: Huber Loss      │           │
│   │   Metric: F1 (Macro)    │    │   Metric: MAE           │           │
│   └─────────────────────────┘    └─────────────────────────┘           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Experiment Tracking

### Run Directory Structure

Each training run creates a unique directory:

```
runs/2026-02-04_14-30-00_classification/
├── checkpoints/
│   ├── carbonet-classifier-best.ckpt     # Best by F1
│   ├── carbonet-classifier-00-0.4521.ckpt
│   └── last.ckpt
├── logs/
│   ├── training.log                       # Human-readable logs
│   └── tensorboard/                       # TensorBoard events
└── config.yaml                            # Config snapshot
```

### Training Log Format

```
[2026-02-04 14:30:15] [INFO    ] [training] ======================================
[2026-02-04 14:30:15] [INFO    ] [training] CarboTrackr Training Pipeline v4.0
[2026-02-04 14:30:15] [INFO    ] [training] Mode: CLASSIFICATION
[2026-02-04 14:35:22] [INFO    ] [training] [Epoch   0] (45.2s) Train Loss: 0.4521 | Val Loss: 0.3892 | Val F1: 0.1245
[2026-02-04 14:40:18] [INFO    ] [training] [Epoch   1] (43.8s) Train Loss: 0.3245 | Val Loss: 0.2891 | Val F1: 0.2567 ★
```

---

## ⚙️ Configuration (v4.0)

### Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `optimizer` | AdamW | Weight decay = 1e-2 |
| `scheduler` | CosineAnnealingWarmRestarts | T_0=20, T_mult=2 |
| `learning_rate` | 3e-4 | Base LR (backbone: 3e-5) |
| `batch_size` | 32 | Optimal for RTX GPU |
| `max_epochs` | 150 | Extended training |
| `gradient_clip` | 0.5 | Stability |

### Augmentation Pipeline

**Training:**
- RandomRotate90, HorizontalFlip, VerticalFlip
- ShiftScaleRotate (shift=0.15, scale=0.15, rotate=20°)
- RandomBrightnessContrast, HueSaturationValue, ColorJitter
- CoarseDropout (CutOut-style regularization)
- GaussNoise, GaussianBlur/MotionBlur
- Normalize (ImageNet stats)

**Validation/Test:**
- Resize + Normalize only

---

## 🔧 Production Features

### 1. Dual Console/File Logging

```python
from src.utils.logger import get_logger, TextLoggingCallback

# Setup logger
logger = get_logger("train", log_dir="./runs/exp_001/logs")
logger.info("Training started")

# PyTorch Lightning callback
callback = TextLoggingCallback(log_dir="./logs", mode="classification")
trainer = pl.Trainer(callbacks=[callback])
```

### 2. Production Augmentation

```python
from src.augmentation import get_train_transforms, get_val_transforms

# Training with full augmentation
train_tfm = get_train_transforms(image_size=224, config={
    "brightness_limit": 0.3,
    "coarse_dropout_prob": 0.4,
})

# Validation (minimal transforms)
val_tfm = get_val_transforms(image_size=224)
```

### 3. Test-Time Augmentation (TTA)

```python
from src.augmentation import get_tta_transforms

tta_transforms = get_tta_transforms(224)
predictions = []
for tfm in tta_transforms:
    aug_image = tfm(image=image)["image"]
    pred = model(aug_image)
    predictions.append(pred)
final_pred = torch.stack(predictions).mean(dim=0)
```

---

## 🌐 API Server

```bash
# Start inference API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Test endpoint
curl -X POST "http://localhost:8000/predict/image" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@food_image.jpg"
```

### Response Format

```json
{
  "ingredients": ["rice", "chicken", "vegetables"],
  "nutrition": {
    "calories": 450.5,
    "fat": 12.3,
    "carbs": 45.2,
    "protein": 28.1
  },
  "confidence": 0.87
}
```

---

## 📈 Metrics

| Mode | Primary Metric | Secondary |
|------|----------------|-----------|
| Classification | F1-Score (Macro) | Precision, Recall |
| Regression | MAE (kCal) | MSE, R² |
| Combined | F1-Score | MAE |

---

## 🔗 Dependencies

Core dependencies (managed by `uv`):

- `pytorch-lightning>=2.0`
- `torch>=2.0`
- `timm>=0.9` (EfficientNetV2-B0)
- `albumentations>=1.3`
- `fastapi>=0.100`
- `pyyaml`
- `pandas`
- `scikit-learn`
- `torchmetrics`

---

## 📚 References

1. Tan, M., & Le, Q. (2021). **EfficientNetV2: Smaller Models and Faster Training.** ICML.
2. Lin, T.-Y., et al. (2017). **Focal Loss for Dense Object Detection.** ICCV.
3. Zhang, H., et al. (2018). **mixup: Beyond Empirical Risk Minimization.** ICLR.
4. Thames, Q., et al. (2021). **Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food.** CVPR.

---

## 📝 License

MIT License - See [LICENSE](LICENSE) for details.
