# CarboTrackr Data Processing & ML Pipeline

> **End-to-end ML pipeline for food recognition: data preprocessing, model training, and inference API.**

This repository contains the complete machine learning pipeline for **CarboTrackr** — a food recognition system that identifies ingredients and estimates nutritional values from food images. Built with PyTorch Lightning for training and FastAPI for inference.

---

## 🎯 Project Overview

CarboTrackr is a mobile health application designed to help users track carbohydrate consumption and manage diabetes. The computer vision component:

- **Identifies food dishes** via multi-label ingredient classification (209 classes)
- **Estimates nutritional values** (Calories, Fat, Carbs, Protein) via regression
- **Model:** EfficientNetV2-S backbone with dual prediction heads (Official PyTorch/torchvision)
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

## 🏗️ Model Architecture

```
                    ┌────────────────────────┐
                    │   Input Image (384²)   │
                    └───────────┬────────────┘
                                │
                    ┌───────────▼────────────┐
                    │    EfficientNetV2-S    │
                    │ (Official PyTorch/     │
                    │  torchvision Model)    │
                    │      1280 features     │
                    └───────────┬────────────┘
                                │
              ┌─────────────────┼─────────────────┐
              │                                   │
    ┌─────────▼─────────┐            ┌────────────▼────────────┐
    │  Regressor Head   │            │   Classifier Head       │
    │  FC(1280→256→64→4)│            │  FC(1280→512→256→209)   │
    │       + ReLU      │            │     + Sigmoid           │
    └─────────┬─────────┘            └────────────┬────────────┘
              │                                   │
    ┌─────────▼─────────┐            ┌────────────▼────────────┐
    │   Nutrition (4)   │            │  Ingredients (209)      │
    │ [Cal, Fat, Carb,  │            │  [Multi-label Probs]    │
    │     Protein]      │            │                         │
    └───────────────────┘            └─────────────────────────┘
```

**Available Backbones (Official PyTorch/torchvision):**
| Model | Parameters | ImageNet Acc@1 | Input Size |
|-------|------------|----------------|------------|
| `efficientnet_v2_s` | 21.5M | 84.2% | 384×384 |
| `efficientnet_v2_m` | 54.1M | 85.1% | 480×480 |
| `efficientnet_v2_l` | 118.5M | 85.8% | 480×480 |

**Loss Function:** `Total = 1.0 × BCEWithLogitsLoss + 0.5 × MSELoss`

**Metrics:**
- Classification: F1-Score (Macro)
- Regression: Mean Absolute Error (MAE)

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
| `batch_size` | 32 | Training batch size |
| `learning_rate` | 1e-3 | Initial learning rate |
| `max_epochs` | 100 | Maximum training epochs |
| `num_workers` | 4 | DataLoader workers |
| `precision` | 16-mixed | Mixed precision training |
| `loss_weights.classification` | 1.0 | BCE loss weight |
| `loss_weights.regression` | 0.5 | MSE loss weight |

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
| **Train/Val/Test** | 80% / 10% / 10% |
| **Image Size** | 224×224 (resized, native 384×384 for EfficientNetV2-S) |
| **Ingredient Classes** | 209 |
| **Nutrition Targets** | Calories, Fat, Carbs, Protein |

---

## 🖥️ Hardware Requirements

**Tested Configuration:**
- Intel Core i7 (11th Gen)
- 32GB RAM
- NVIDIA GeForce RTX 3060 Laptop GPU
- CUDA 12.4

**Optimizations:**
- Mixed precision training (FP16)
- `pin_memory=True` for faster GPU transfers
- `num_workers=4` for parallel data loading
- Persistent workers to reduce startup overhead

---

## 📚 References

- Tan, M., & Le, Q. (2021). *EfficientNetV2: Smaller Models and Faster Training.* ICML.
- Thames, Q., et al. (2021). *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food.* CVPR.
- PyTorch EfficientNetV2 Documentation: https://pytorch.org/vision/main/models/efficientnetv2.html

---

## 📄 License

This project is for educational and research purposes. The Nutrition5k dataset is provided by Google Research under its respective license.
