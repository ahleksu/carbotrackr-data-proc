# CarboTrackr Data Processing Pipeline

> **Data preprocessing and validation pipeline for the CarboTrackr food recognition system.**

This repository contains the local data preprocessing pipeline that prepares the **Nutrition5k** dataset for training a production-grade computer vision model. It validates image integrity, aligns metadata, generates multi-label classification targets, and stages assets for upload to **AWS SageMaker**.

---

## Project Context

CarboTrackr is a production-ready computer vision system that:
- **Identifies food dishes** from images (multi-label ingredient classification)
- **Infers nutritional values** (calories, fat, carbs, protein) via regression
- Integrates with a **React-based mobile client**
- Uses **EfficientNetV2-B0** as the core model backbone (transfer learning)

This pipeline is the first step in the ML lifecycle — transforming raw dataset files into a clean, validated, SageMaker-ready format.

---

## Dataset

| Property           | Value                                                     |
|--------------------|-----------------------------------------------------------|
| **Primary Source** | [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) |
| **Operational Set**| Kaggle streamlined version (~23.5 GB)                     |
| **Image Sources**  | Overhead RGB + Depth (`realsense_overhead/`), Side angles (`side_angles/`) |
| **Metadata Files** | `dish_nutrition_values.csv`, `dish_ingredients.csv`, `ingredients_metadata.csv` |

---

## Pipeline Overview

```
archive/                              processed_dataset/
├── imagery/                          ├── overhead/
│   ├── realsense_overhead/           │   ├── rgb/
│   │   └── <dish_id>/                │   ├── depth_raw/
│   │       ├── rgb.png               │   └── depth_color/
│   │       ├── depth_raw.png         ├── side_angles/
│   │       └── depth_color.png       │   ├── camera_A/
│   └── side_angles/            →     │   ├── camera_B/
│       └── <dish_id>/                │   ├── camera_C/
│           ├── camera_Aframe*.jpeg   │   └── camera_D/
│           ├── camera_Bframe*.jpeg   ├── aligned_metadata.csv
│           ├── camera_Cframe*.jpeg   ├── ingredient_labels.json
│           └── camera_Dframe*.jpeg   └── dataset_statistics.md
├── dish_nutrition_values.csv
├── dish_ingredients.csv
└── ingredients_metadata.csv
```

### What It Does

1. **Loads metadata** from all CSV files (nutrition values, ingredients, metadata)
2. **Scans** imagery directories for RGB, depth, and side-angle images
3. **Validates image integrity** using PIL (prevents training failures)
4. **Generates multi-label targets** for ingredient classification (209 unique ingredients)
5. **Copies valid images** to a flattened staging folder structure
6. **Generates `aligned_metadata.csv`** with paths and target variables
7. **Creates `ingredient_labels.json`** with vocabulary mapping for classification
8. **Produces `dataset_statistics.md`** with comprehensive before/after analysis

---

## Quickstart

### Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-org>/carbotrackr-data-proc.git
cd carbotrackr-data-proc

# Install dependencies with uv
uv sync
```

### Dataset Setup

1. Download the [Nutrition5k dataset from Kaggle](https://www.kaggle.com/datasets/google-research-datasets/nutrition5k)
2. Extract to the `archive/` directory:
   ```
   archive/
   ├── imagery/
   │   ├── realsense_overhead/
   │   └── side_angles/
   ├── dish_nutrition_values.csv
   ├── dish_ingredients.csv
   └── ingredients_metadata.csv
   ```

### Run the Pipeline

```bash
uv run python main.py
```

### Expected Output

```
============================================================
] CarboTrackr Data Preprocessing Pipeline
============================================================

[1/6] Loading data sources...
    - Nutrition records: 4,768
    - Ingredient records: 27,225
    - Unique ingredients: 209
    - Overhead image folders: 3,490
    - Side-angle image folders: 4,793

[2/6] Computing initial dataset statistics...
[3/6] Building ingredient vocabulary for multi-label classification...
    - Vocabulary size: 209 ingredients
[4/6] Creating output directory structure...
[5/6] Processing dishes and validating data integrity...
Processing: 100%|████████████████████████████| 4768/4768 [03:26<00:00, 23.11it/s]
[6/6] Saving outputs and generating statistics report...

============================================================
] PREPROCESSING COMPLETE!
============================================================

  Original Records:     4,768
  Valid Dishes:         2,628
  Excluded:             2,140
  Retention Rate:       55.1%

  Output Location:      ./processed_dataset
  Statistics Report:    ./processed_dataset/dataset_statistics.md
============================================================
```

---

## Output Structure

```
processed_dataset/
├── overhead/
│   ├── rgb/                    # 2,628 overhead RGB images
│   ├── depth_raw/              # 2,628 raw depth maps
│   └── depth_color/            # 2,628 colorized depth images
├── side_angles/
│   ├── camera_A/               # 2,628 side-angle view A
│   ├── camera_B/               # 2,628 side-angle view B
│   ├── camera_C/               # 2,628 side-angle view C
│   └── camera_D/               # 2,628 side-angle view D
├── aligned_metadata.csv        # Master metadata with all paths & targets
├── ingredient_labels.json      # Multi-label vocabulary mapping
└── dataset_statistics.md       # Comprehensive statistics report
```

### Output Files

| File | Description |
|------|-------------|
| `aligned_metadata.csv` | Contains nutrition values, image paths, and multi-label ingredient indices |
| `ingredient_labels.json` | Maps ingredient names to indices for classification |
| `dataset_statistics.md` | Before/after analysis with exclusion reasons |

### Target Variables

**Regression Targets (Nutrition):**
- `calories` - Total caloric content
- `mass` - Total mass in grams
- `fat` - Fat content in grams
- `carb` - Carbohydrate content in grams
- `protein` - Protein content in grams

**Multi-Label Classification Targets (Ingredients):**
- 194 unique ingredient classes in the final dataset
- Binary vector encoding stored as index lists per dish
- Full vocabulary mapping in `ingredient_labels.json`

---

## Data Validation

The pipeline enforces strict validation, requiring **all** of the following for each dish:

| Requirement | Description |
|-------------|-------------|
| Overhead RGB | `rgb.png` must exist and be valid |
| Overhead Depth (raw) | `depth_raw.png` must exist and be valid |
| Overhead Depth (color) | `depth_color.png` must exist and be valid |
| Side-angle Camera A | `camera_Aframe001.jpeg` must exist and be valid |
| Side-angle Camera B | `camera_Bframe001.jpeg` must exist and be valid |
| Side-angle Camera C | `camera_Cframe001.jpeg` must exist and be valid |
| Side-angle Camera D | `camera_Dframe001.jpeg` must exist and be valid |
| Ingredient Data | Dish must have entries in `dish_ingredients.csv` |

Dishes missing any requirement are excluded and logged in the statistics report.

---

## Dependencies

| Package   | Version  | Purpose                        |
|-----------|----------|--------------------------------|
| `pandas`  | ≥3.0.0   | Metadata processing            |
| `pillow`  | ≥12.1.0  | Image validation               |
| `numpy`   | ≥2.0.0   | Array operations               |
| `boto3`   | ≥1.42.39 | AWS SDK (for future S3 upload) |
| `tqdm`    | ≥4.67.2  | Progress bars                  |

---

## Next Steps

After running this pipeline:

1. **Upload to S3** — Stage `processed_dataset/` to your training bucket
2. **Generate Training Manifest** — Create SageMaker-compatible manifest from `aligned_metadata.csv`
3. **Launch Training Job** — Train EfficientNetV2-B0 with multi-head architecture:
   - **Head 1:** Multi-label classification for ingredient identification
   - **Head 2:** Regression for nutritional value prediction

---

## Project Constraints

| Constraint         | Value                                  |
|--------------------|----------------------------------------|
| **Model**          | EfficientNetV2-B0 (ImageNet pretrained)|
| **Training**       | Transfer learning only                 |
| **Platform**       | AWS SageMaker (Managed Spot)           |
| **Timeline**       | 2 weeks total                          |
| **Inference**      | Serverless (where applicable)          |

---

## License

This project is for educational and research purposes. The Nutrition5k dataset is provided by Google Research under its respective license.
