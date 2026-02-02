# CarboTrackr Data Processing Pipeline

> **Data preprocessing and validation pipeline for the CarboTrackr food recognition system.**

This repository contains the local data preprocessing pipeline that prepares the **Nutrition5k** dataset for training a production-grade computer vision model. It validates image integrity, aligns metadata, and stages assets for upload to **AWS SageMaker**.

---

## Project Context

CarboTrackr is a production-ready computer vision system that:
- **Identifies food dishes** from images
- **Infers nutritional values** (calories, fat, carbs, protein)
- Integrates with a **React-based mobile client**
- Uses **EfficientNetV2-B0** as the core model backbone (transfer learning)

This pipeline is the first step in the ML lifecycle — transforming raw dataset files into a clean, validated, SageMaker-ready format.

---

## Dataset

| Property           | Value                                                     |
|--------------------|-----------------------------------------------------------|
| **Primary Source** | [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) |
| **Operational Set**| Kaggle streamlined version (~23.5 GB)                     |
| **Image Source**   | Overhead depth camera (`realsense_overhead/`)             |
| **Metadata Files** | `dish_nutrition_values.csv`, `dish_ingredients.csv`, `ingredients_metadata.csv` |

---

## Pipeline Overview

```
archive/                          processed_dataset/
├── imagery/                      ├── overhead/
│   └── realsense_overhead/       │   ├── <dish_id>.png
│       └── <dish_id>/            │   └── ...
│           └── rgb.png     →     └── aligned_metadata.csv
└── dish_nutrition_values.csv
```

### What It Does

1. **Loads metadata** from `dish_nutrition_values.csv`
2. **Scans** the `realsense_overhead/` directory for RGB images
3. **Validates image integrity** using PIL (prevents training failures)
4. **Copies valid images** to a flattened staging folder (`processed_dataset/overhead/`)
5. **Generates `aligned_metadata.csv`** with updated paths for training manifests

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
   │   └── realsense_overhead/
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
] Starting Preprocessing...
] Loaded Metadata: 5006 records.
] Scanning images and validating integrity...
100%|██████████| 5006/5006 [00:XX<00:00, XX.XXit/s]
------------------------------
] SUCCESS!
] Original Records: 5006
] Valid Overhead Images: 3244
] Output Location: ./processed_dataset
------------------------------
```

---

## Output Structure

```
processed_dataset/
├── overhead/
│   ├── dish_1556580524.png
│   ├── dish_1556580537.png
│   └── ... (3,244 validated images)
└── aligned_metadata.csv
```

The `aligned_metadata.csv` file contains all original nutrition columns plus an `image_path` column pointing to the flattened image filename — ready for SageMaker training manifest generation.

---

## Dependencies

| Package   | Version  | Purpose                        |
|-----------|----------|--------------------------------|
| `pandas`  | ≥3.0.0   | Metadata processing            |
| `pillow`  | ≥12.1.0  | Image validation               |
| `boto3`   | ≥1.42.39 | AWS SDK (for future S3 upload) |
| `tqdm`    | ≥4.67.2  | Progress bars                  |

---

## Next Steps

After running this pipeline:

1. **Upload to S3** — Stage `processed_dataset/` to your training bucket
2. **Generate Training Manifest** — Create SageMaker-compatible manifest from `aligned_metadata.csv`
3. **Launch Training Job** — Train EfficientNetV2-B0 with multi-head architecture on SageMaker

---

## Project Constraints

| Constraint         | Value                                  |
|--------------------|----------------------------------------|
| **Model**          | EfficientNetV2-B0 (ImageNet pretrained)|
| **Training**       | Transfer learning only                 |
| **Platform**       | AWS SageMaker (Managed Spot)            |
| **Timeline**       | 2 weeks total                          |
| **Inference**      | Serverless (where applicable)          |

---

## License

This project is for educational and research purposes. The Nutrition5k dataset is provided by Google Research under its respective license.
