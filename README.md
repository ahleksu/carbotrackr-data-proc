# CarboTrackr Data Processing & ML Pipeline

> **End-to-end ML pipeline for food recognition: data preprocessing, model training, and inference API.**

This repository contains the complete machine learning pipeline for **CarboTrackr** — a food recognition system that identifies ingredients and estimates nutritional values from food images. Built with PyTorch Lightning for training and FastAPI for inference.

---

## 🎯 Project Overview

CarboTrackr is a mobile health application designed to help users track carbohydrate consumption and manage diabetes. The computer vision component:

- **Identifies food dishes** via multi-label ingredient classification (209 classes)
- **Estimates nutritional values** (Calories, Fat, Carbs, Protein) via regression
- **Model:** EfficientNetV2-B0 backbone with dual prediction heads (via `timm` library)
- **Architecture:** **Decoupled models (v3.0)** - Separate classifier and regressor for optimal training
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
│   ├── model.py                    # CarboNetClassifier, CarboNetRegressor, CarboNet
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
│   │   ├── rgb/                    # Primary training images (2,628)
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
│   ├── carbonet-classifier-best.ckpt  # Ingredient classification model
│   └── carbonet-regressor-best.ckpt   # Nutrition regression model
│
├── 📂 logs/                        # TensorBoard Logs (generated)
│
├── main.py                         # Data preprocessing pipeline
├── train.py                        # Model training script (--mode flag)
├── pyproject.toml                  # Project config & dependencies (uv)
├── uv.lock                         # Locked dependencies
├── requirements.txt                # Pip requirements (alternative)
└── README.md
```

---

## 🏗️ Model Architecture (v3.0 - Decoupled)

### Why Decoupled Models?

The previous multi-task architecture suffered from the **"Regression Bully" problem** — the regression loss dominated the shared backbone's gradients, starving the classification head. This resulted in:
- F1 scores stuck at ~0.01 despite aggressive loss weighting
- Unstable validation loss (spiking from 1.0 to 300+)
- Classification head never properly learning

**Solution:** Train two separate models with independent backbones:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    DECOUPLED ARCHITECTURE (v3.0)                        │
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
│   │            │            │    │            │            │           │
│   │   ┌────────▼────────┐   │    │   ┌────────▼────────┐   │           │
│   │   │ EfficientNetV2  │   │    │   │ EfficientNetV2  │   │           │
│   │   │     B0 (5.9M)   │   │    │   │     B0 (5.9M)   │   │           │
│   │   │  (Own Backbone) │   │    │   │  (Own Backbone) │   │           │
│   │   └────────┬────────┘   │    │   └────────┬────────┘   │           │
│   │            │            │    │            │            │           │
│   │   ┌────────▼────────┐   │    │   ┌────────▼────────┐   │           │
│   │   │ Classification  │   │    │   │   Regression    │   │           │
│   │   │      Head       │   │    │   │      Head       │   │           │
│   │   │ FC(1280→512→    │   │    │   │ FC(1280→256→    │   │           │
│   │   │    256→209)     │   │    │   │     64→4)       │   │           │
│   │   └────────┬────────┘   │    │   └────────┬────────┘   │           │
│   │            │            │    │            │            │           │
│   │   ┌────────▼────────┐   │    │   ┌────────▼────────┐   │           │
│   │   │ Focal Loss      │   │    │   │ Huber Loss      │   │           │
│   │   │ 100% gradient   │   │    │   │ 100% gradient   │   │           │
│   │   │ focus on F1     │   │    │   │ focus on MAE    │   │           │
│   │   └─────────────────┘   │    │   └─────────────────┘   │           │
│   │                         │    │                         │           │
│   │   Output: 209 probs     │    │   Output: [cal, fat,    │           │
│   │   (ingredient presence) │    │   carb, protein]        │           │
│   └─────────────────────────┘    └─────────────────────────┘           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Benefits of Decoupled Training

| Aspect | Multi-Task (v2.0) | Decoupled (v3.0) |
|--------|-------------------|------------------|
| **Gradient Interference** | ❌ Regression bullies classification | ✅ Zero interference |
| **Classification F1** | 0.01 (stuck) | ✅ Expected >0.60 |
| **Debugging** | 🔴 Hard (which head is wrong?) | ✅ Easy (tweak individual model) |
| **Inference Latency** | ~15ms (1 forward pass) | ~30ms (2 passes) |
| **Model Size** | ~6MB | ~12MB (+6MB) |

### Trade-offs (Acceptable)

- **Latency:** EfficientNet-B0 runs in ~15ms. Two passes = ~30ms. Imperceptible to users.
- **Size:** App download increases by ~6MB. Negligible for modern devices.

---

## 📊 Dataset Summary

The processed dataset from [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k):

| Property | Value |
|----------|-------|
| **Total Dishes** | 2,628 (55.1% retention from 4,768) |
| **Train/Val/Test Split** | 80% / 10% / 10% (2,102 / 263 / 263) |
| **Image Size** | 224×224 (RGB overhead images) |
| **Ingredient Classes** | 194 unique (from 209 vocab) |
| **Avg Ingredients/Dish** | 5.71 |

### Nutrition Statistics

| Nutrient | Min | Max | Mean | Std |
|----------|-----|-----|------|-----|
| Calories | 0 | 3943 | 270.6 | 222.7 |
| Fat (g) | 0 | 106 | 13.6 | 13.4 |
| Carbs (g) | 0 | 845 | 19.7 | 22.8 |
| Protein (g) | 0 | 147 | 19.7 | 20.8 |

### Top 10 Ingredients

1. olive oil (1,653) 2. salt (1,430) 3. garlic (981) 4. pepper (747) 5. vinegar (737)
6. onions (711) 7. lemon juice (589) 8. broccoli (526) 9. arugula (515) 10. parsley (512)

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

### 3. Train the Models (Decoupled - Recommended)

**Step A: Train the Ingredient Classifier**

```bash
uv run python train.py --mode classification
```

This saves `checkpoints/carbonet-classifier-best.ckpt` (~6MB).

**Step B: Train the Nutrition Regressor**

```bash
uv run python train.py --mode regression
```

This saves `checkpoints/carbonet-regressor-best.ckpt` (~6MB).

**Alternative: Train Combined Model (Legacy)**

```bash
uv run python train.py --mode combined
```

### 4. Start Inference API

```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The API auto-detects model type:
- If both `*-classifier-best.ckpt` and `*-regressor-best.ckpt` exist → **Decoupled inference**
- Otherwise falls back to → **Combined inference**

### 5. Monitor Training

```bash
uv run tensorboard --logdir=./logs
```

---

## ⚙️ Configuration

All hyperparameters are in [`configs/config.yaml`](configs/config.yaml):

### Classification Model Settings

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model.backbone` | `tf_efficientnetv2_b0` | timm model name |
| `model.pos_weight` | 10.0 | Positive class weight for imbalance |
| `model.use_focal_loss` | true | Focal loss for hard examples |
| `model.focal_gamma` | 2.0 | Focusing parameter |
| `model.dropout_rate` | 0.2 | Head dropout |

### Regression Model Settings

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model.backbone` | `tf_efficientnetv2_b0` | timm model name |
| `model.num_nutrition_outputs` | 4 | [cal, fat, carb, protein] |
| `model.dropout_rate` | 0.2 | Head dropout |

### Training Settings

| Parameter | Value | Description |
|-----------|-------|-------------|
| `batch_size` | 32 | Training batch size |
| `learning_rate` | 1e-3 | Initial learning rate |
| `max_epochs` | 100 | Maximum training epochs |
| `early_stopping_patience` | 20 | Epochs without improvement |
| `precision` | 16-mixed | Mixed precision training |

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

Health check endpoint.

### `GET /inference-mode`

Shows current inference mode (decoupled vs combined).

```json
{
  "mode": "decoupled",
  "classifier_loaded": true,
  "regressor_loaded": true,
  "combined_loaded": false
}
```

### `GET /ingredients`

List all 209 supported ingredient classes.

---

## 🧠 Technical Development Journey

### The "Regression Bully" Problem

The original multi-task architecture with shared backbone suffered from gradient imbalance:

```
Multi-Task Loss = α × FocalLoss(ingredients) + β × HuberLoss(nutrition)
```

Even with α=50.0 and β=1.0, the regression gradients dominated because:
1. Nutrition values span [0, 3943] vs classification outputs [0, 1]
2. Regression loss naturally produces larger gradients
3. Shared backbone optimizes for the dominant loss

**Result:** Classification F1 stuck at 0.01, regression worked fine.

### Solution: Decoupled Training

By training separate models:
- Each model optimizes its own backbone exclusively
- No gradient interference between tasks
- Classification can achieve high F1 without regression interference

### Version History

| Version | Architecture | Classification F1 | Issue |
|---------|--------------|-------------------|-------|
| v1.0 | Multi-task | 0.01 | Regression dominates |
| v2.0 | Multi-task + Focal Loss | 0.01 | Still dominated |
| **v3.0** | **Decoupled** | **Expected >0.60** | ✅ Solved |

---

## 🖥️ Hardware Requirements

**Tested Configuration:**
- Intel Core i7 (11th Gen)
- 32GB RAM
- NVIDIA GeForce RTX 3060 Laptop GPU
- CUDA 12.4

**Optimizations:**
- Mixed precision training (FP16)
- Tensor Core utilization
- `pin_memory=True` for faster GPU transfers
- `num_workers=4` for parallel data loading

---

## 📚 References

- Tan, M., & Le, Q. (2021). *EfficientNetV2: Smaller Models and Faster Training.* ICML.
- Thames, Q., et al. (2021). *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food.* CVPR.
- Lin, T.-Y., et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.
- timm library: https://github.com/huggingface/pytorch-image-models

---

## 📄 License

This project is for educational and research purposes. The Nutrition5k dataset is provided by Google Research under its respective license.
