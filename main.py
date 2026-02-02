import os
import shutil
import json
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from datetime import datetime
from collections import Counter

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input paths
RAW_OVERHEAD_DIR = os.path.join(BASE_DIR, "archive", "imagery", "realsense_overhead")
RAW_SIDE_DIR = os.path.join(BASE_DIR, "archive", "imagery", "side_angles")
NUTRITION_CSV = os.path.join(BASE_DIR, "archive", "dish_nutrition_values.csv")
INGREDIENTS_CSV = os.path.join(BASE_DIR, "archive", "dish_ingredients.csv")
INGREDIENTS_META_CSV = os.path.join(BASE_DIR, "archive", "ingredients_metadata.csv")

# Output directories
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_dataset")
OUTPUT_OVERHEAD_RGB = os.path.join(OUTPUT_DIR, "overhead", "rgb")
OUTPUT_OVERHEAD_DEPTH = os.path.join(OUTPUT_DIR, "overhead", "depth_raw")
OUTPUT_OVERHEAD_DEPTH_COLOR = os.path.join(OUTPUT_DIR, "overhead", "depth_color")
OUTPUT_SIDE_A = os.path.join(OUTPUT_DIR, "side_angles", "camera_A")
OUTPUT_SIDE_B = os.path.join(OUTPUT_DIR, "side_angles", "camera_B")
OUTPUT_SIDE_C = os.path.join(OUTPUT_DIR, "side_angles", "camera_C")
OUTPUT_SIDE_D = os.path.join(OUTPUT_DIR, "side_angles", "camera_D")

# Output files
OUTPUT_METADATA_CSV = os.path.join(OUTPUT_DIR, "aligned_metadata.csv")
OUTPUT_INGREDIENTS_JSON = os.path.join(OUTPUT_DIR, "ingredient_labels.json")
OUTPUT_STATS_MD = os.path.join(OUTPUT_DIR, "dataset_statistics.md")


def validate_image(img_path: str) -> bool:
    """Check if an image file exists and is valid."""
    if not os.path.exists(img_path):
        return False
    try:
        with Image.open(img_path) as img:
            img.verify()
        return True
    except (IOError, SyntaxError):
        return False


def get_side_angle_frame(dish_folder: str, camera: str, frame_num: int = 1) -> str | None:
    """Get the path to a specific side angle frame."""
    frame_pattern = f"camera_{camera}frame{frame_num:03d}.jpeg"
    frame_path = os.path.join(dish_folder, frame_pattern)
    if validate_image(frame_path):
        return frame_path
    return None


def build_ingredient_vocabulary(ingredients_df: pd.DataFrame) -> dict:
    """Build a vocabulary mapping from ingredient names to indices."""
    # Filter out NaN values and get unique ingredients
    valid_ingredients = ingredients_df['ingr_name'].dropna().unique()
    unique_ingredients = sorted([str(i) for i in valid_ingredients])
    return {name: idx for idx, name in enumerate(unique_ingredients)}


def get_multi_label_target(dish_id: str, ingredients_df: pd.DataFrame, vocab: dict) -> list:
    """Generate multi-label binary vector for ingredients in a dish."""
    dish_ingredients = ingredients_df[ingredients_df['dish_id'] == dish_id]['ingr_name'].unique()
    label_vector = [0] * len(vocab)
    for ingr in dish_ingredients:
        if ingr in vocab:
            label_vector[vocab[ingr]] = 1
    return label_vector


def compute_initial_stats(nutrition_df: pd.DataFrame, ingredients_df: pd.DataFrame,
                          overhead_dishes: set, side_dishes: set) -> dict:
    """Compute statistics of the initial/raw dataset."""
    stats = {
        'total_dishes_in_metadata': len(nutrition_df),
        'total_ingredient_records': len(ingredients_df),
        'unique_ingredients': ingredients_df['ingr_name'].nunique(),
        'overhead_image_folders': len(overhead_dishes),
        'side_angle_image_folders': len(side_dishes),
        'nutrition_columns': list(nutrition_df.columns),
        'nutrition_stats': {},
        'ingredient_frequency': {}
    }
    
    # Nutrition statistics
    for col in ['calories', 'mass', 'fat', 'carb', 'protein']:
        if col in nutrition_df.columns:
            stats['nutrition_stats'][col] = {
                'min': float(nutrition_df[col].min()),
                'max': float(nutrition_df[col].max()),
                'mean': float(nutrition_df[col].mean()),
                'median': float(nutrition_df[col].median()),
                'std': float(nutrition_df[col].std())
            }
    
    # Top 20 most common ingredients
    ingr_counts = ingredients_df['ingr_name'].value_counts().head(20)
    stats['ingredient_frequency'] = ingr_counts.to_dict()
    
    # Ingredients per dish stats
    ingr_per_dish = ingredients_df.groupby('dish_id').size()
    stats['ingredients_per_dish'] = {
        'min': int(ingr_per_dish.min()),
        'max': int(ingr_per_dish.max()),
        'mean': float(ingr_per_dish.mean()),
        'median': float(ingr_per_dish.median())
    }
    
    return stats


def generate_statistics_report(initial_stats: dict, final_stats: dict, 
                               exclusion_reasons: dict, output_path: str):
    """Generate a markdown report of dataset statistics."""
    
    report = f"""# CarboTrackr Dataset Processing Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. Initial Dataset Overview

### 1.1 Data Sources
| Source | Count |
|--------|-------|
| Dishes in metadata (nutrition CSV) | {initial_stats['total_dishes_in_metadata']:,} |
| Ingredient records | {initial_stats['total_ingredient_records']:,} |
| Unique ingredients | {initial_stats['unique_ingredients']:,} |
| Overhead image folders | {initial_stats['overhead_image_folders']:,} |
| Side-angle image folders | {initial_stats['side_angle_image_folders']:,} |

### 1.2 Nutrition Value Statistics (Initial)
| Nutrient | Min | Max | Mean | Median | Std |
|----------|-----|-----|------|--------|-----|
"""
    for nutrient, values in initial_stats['nutrition_stats'].items():
        report += f"| {nutrient} | {values['min']:.2f} | {values['max']:.2f} | {values['mean']:.2f} | {values['median']:.2f} | {values['std']:.2f} |\n"

    report += f"""
### 1.3 Ingredients Per Dish
| Metric | Value |
|--------|-------|
| Minimum | {initial_stats['ingredients_per_dish']['min']} |
| Maximum | {initial_stats['ingredients_per_dish']['max']} |
| Average | {initial_stats['ingredients_per_dish']['mean']:.2f} |
| Median | {initial_stats['ingredients_per_dish']['median']:.1f} |

### 1.4 Top 20 Most Common Ingredients
| Rank | Ingredient | Occurrences |
|------|------------|-------------|
"""
    for rank, (ingr, count) in enumerate(initial_stats['ingredient_frequency'].items(), 1):
        report += f"| {rank} | {ingr} | {count:,} |\n"

    report += f"""
---

## 2. Data Exclusion Summary

### 2.1 Reasons for Exclusion
| Reason | Count |
|--------|-------|
| Missing overhead RGB | {exclusion_reasons.get('missing_overhead_rgb', 0):,} |
| Missing overhead depth (raw) | {exclusion_reasons.get('missing_overhead_depth_raw', 0):,} |
| Missing overhead depth (color) | {exclusion_reasons.get('missing_overhead_depth_color', 0):,} |
| Missing side-angle images | {exclusion_reasons.get('missing_side_angles', 0):,} |
| Missing ingredient data | {exclusion_reasons.get('missing_ingredients', 0):,} |
| Corrupt images | {exclusion_reasons.get('corrupt_images', 0):,} |
| **Total excluded** | **{exclusion_reasons.get('total_excluded', 0):,}** |

---

## 3. Final Processed Dataset

### 3.1 Dataset Size
| Metric | Count |
|--------|-------|
| Total valid dishes | {final_stats['total_valid_dishes']:,} |
| Total images (all types) | {final_stats['total_images']:,} |
| Unique ingredients in final set | {final_stats['unique_ingredients']:,} |

### 3.2 Image Breakdown
| Image Type | Count |
|------------|-------|
| Overhead RGB | {final_stats['overhead_rgb']:,} |
| Overhead Depth (raw) | {final_stats['overhead_depth_raw']:,} |
| Overhead Depth (color) | {final_stats['overhead_depth_color']:,} |
| Side-angle Camera A | {final_stats['side_camera_a']:,} |
| Side-angle Camera B | {final_stats['side_camera_b']:,} |
| Side-angle Camera C | {final_stats['side_camera_c']:,} |
| Side-angle Camera D | {final_stats['side_camera_d']:,} |

### 3.3 Final Nutrition Statistics
| Nutrient | Min | Max | Mean | Median | Std |
|----------|-----|-----|------|--------|-----|
"""
    for nutrient, values in final_stats['nutrition_stats'].items():
        report += f"| {nutrient} | {values['min']:.2f} | {values['max']:.2f} | {values['mean']:.2f} | {values['median']:.2f} | {values['std']:.2f} |\n"

    report += f"""
### 3.4 Data Retention Rate
| Metric | Value |
|--------|-------|
| Original dishes | {initial_stats['total_dishes_in_metadata']:,} |
| Final dishes | {final_stats['total_valid_dishes']:,} |
| Retention rate | {(final_stats['total_valid_dishes'] / initial_stats['total_dishes_in_metadata'] * 100):.1f}% |

---

## 4. Output Structure

```
processed_dataset/
├── overhead/
│   ├── rgb/              # Overhead RGB images ({final_stats['overhead_rgb']} files)
│   ├── depth_raw/        # Raw depth maps ({final_stats['overhead_depth_raw']} files)
│   └── depth_color/      # Colorized depth ({final_stats['overhead_depth_color']} files)
├── side_angles/
│   ├── camera_A/         # Side angle view A ({final_stats['side_camera_a']} files)
│   ├── camera_B/         # Side angle view B ({final_stats['side_camera_b']} files)
│   ├── camera_C/         # Side angle view C ({final_stats['side_camera_c']} files)
│   └── camera_D/         # Side angle view D ({final_stats['side_camera_d']} files)
├── aligned_metadata.csv  # Master metadata with paths and targets
├── ingredient_labels.json # Multi-label encoding info
└── dataset_statistics.md # This report
```

## 5. Target Variables

### 5.1 Regression Targets (Nutrition)
- `calories` - Total caloric content
- `mass` - Total mass in grams
- `fat` - Fat content in grams
- `carb` - Carbohydrate content in grams
- `protein` - Protein content in grams

### 5.2 Multi-Label Classification Targets (Ingredients)
- Total ingredient classes: **{final_stats['unique_ingredients']}**
- Binary vector encoding stored in `ingredient_labels.json`
- Each dish has a multi-hot encoded vector indicating presence of ingredients

---

*Report generated by CarboTrackr Data Preprocessing Pipeline*
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)


def main():
    print("=" * 60)
    print("] CarboTrackr Data Preprocessing Pipeline")
    print("=" * 60)
    
    # =========================================================================
    # 1. LOAD ALL DATA SOURCES
    # =========================================================================
    print("\n[1/6] Loading data sources...")
    
    nutrition_df = pd.read_csv(NUTRITION_CSV, dtype={'dish_id': str})
    ingredients_df = pd.read_csv(INGREDIENTS_CSV, dtype={'dish_id': str})
    ingredients_meta_df = pd.read_csv(INGREDIENTS_META_CSV)
    
    print(f"    - Nutrition records: {len(nutrition_df):,}")
    print(f"    - Ingredient records: {len(ingredients_df):,}")
    print(f"    - Unique ingredients: {ingredients_df['ingr_name'].nunique()}")
    
    # Get set of dish folders that exist in imagery
    overhead_dishes = set()
    side_dishes = set()
    
    if os.path.exists(RAW_OVERHEAD_DIR):
        overhead_dishes = {d for d in os.listdir(RAW_OVERHEAD_DIR) 
                          if os.path.isdir(os.path.join(RAW_OVERHEAD_DIR, d))}
    
    if os.path.exists(RAW_SIDE_DIR):
        side_dishes = {d for d in os.listdir(RAW_SIDE_DIR) 
                       if os.path.isdir(os.path.join(RAW_SIDE_DIR, d))}
    
    print(f"    - Overhead image folders: {len(overhead_dishes):,}")
    print(f"    - Side-angle image folders: {len(side_dishes):,}")
    
    # =========================================================================
    # 2. COMPUTE INITIAL STATISTICS
    # =========================================================================
    print("\n[2/6] Computing initial dataset statistics...")
    initial_stats = compute_initial_stats(nutrition_df, ingredients_df, 
                                          overhead_dishes, side_dishes)
    
    # =========================================================================
    # 3. BUILD INGREDIENT VOCABULARY
    # =========================================================================
    print("\n[3/6] Building ingredient vocabulary for multi-label classification...")
    ingredient_vocab = build_ingredient_vocabulary(ingredients_df)
    print(f"    - Vocabulary size: {len(ingredient_vocab)} ingredients")
    
    # =========================================================================
    # 4. CREATE OUTPUT STRUCTURE
    # =========================================================================
    print("\n[4/6] Creating output directory structure...")
    
    if os.path.exists(OUTPUT_DIR):
        try:
            shutil.rmtree(OUTPUT_DIR)
        except PermissionError as e:
            print(f"    Warning: Could not remove existing output dir: {e}")
            print("    Attempting to continue with existing directory...")
            # Clear subdirectories that we can
            for subdir in [OUTPUT_OVERHEAD_RGB, OUTPUT_OVERHEAD_DEPTH, OUTPUT_OVERHEAD_DEPTH_COLOR,
                          OUTPUT_SIDE_A, OUTPUT_SIDE_B, OUTPUT_SIDE_C, OUTPUT_SIDE_D]:
                if os.path.exists(subdir):
                    for f in os.listdir(subdir):
                        try:
                            os.remove(os.path.join(subdir, f))
                        except:
                            pass
    
    for dir_path in [OUTPUT_OVERHEAD_RGB, OUTPUT_OVERHEAD_DEPTH, OUTPUT_OVERHEAD_DEPTH_COLOR,
                     OUTPUT_SIDE_A, OUTPUT_SIDE_B, OUTPUT_SIDE_C, OUTPUT_SIDE_D]:
        os.makedirs(dir_path, exist_ok=True)
    
    # =========================================================================
    # 5. PROCESS AND VALIDATE DATA
    # =========================================================================
    print("\n[5/6] Processing dishes and validating data integrity...")
    
    valid_records = []
    exclusion_reasons = Counter()
    image_counts = {
        'overhead_rgb': 0, 'overhead_depth_raw': 0, 'overhead_depth_color': 0,
        'side_camera_a': 0, 'side_camera_b': 0, 'side_camera_c': 0, 'side_camera_d': 0
    }
    
    # Get dishes that have ingredient data
    dishes_with_ingredients = set(ingredients_df['dish_id'].unique())
    
    for _, row in tqdm(nutrition_df.iterrows(), total=len(nutrition_df), desc="Processing"):
        dish_id = row['dish_id']
        is_valid = True
        
        # --- CHECK 1: Ingredient data exists ---
        if dish_id not in dishes_with_ingredients:
            exclusion_reasons['missing_ingredients'] += 1
            is_valid = False
            continue
        
        # --- CHECK 2: Overhead images ---
        overhead_folder = os.path.join(RAW_OVERHEAD_DIR, dish_id)
        if dish_id not in overhead_dishes:
            exclusion_reasons['missing_overhead_rgb'] += 1
            is_valid = False
            continue
        
        rgb_path = os.path.join(overhead_folder, "rgb.png")
        depth_raw_path = os.path.join(overhead_folder, "depth_raw.png")
        depth_color_path = os.path.join(overhead_folder, "depth_color.png")
        
        if not validate_image(rgb_path):
            exclusion_reasons['missing_overhead_rgb'] += 1
            is_valid = False
            continue
        
        if not validate_image(depth_raw_path):
            exclusion_reasons['missing_overhead_depth_raw'] += 1
            is_valid = False
            continue
            
        if not validate_image(depth_color_path):
            exclusion_reasons['missing_overhead_depth_color'] += 1
            is_valid = False
            continue
        
        # --- CHECK 3: Side angle images (at least one frame from each camera) ---
        side_folder = os.path.join(RAW_SIDE_DIR, dish_id)
        side_images = {}
        
        if dish_id not in side_dishes:
            exclusion_reasons['missing_side_angles'] += 1
            is_valid = False
            continue
        
        # Try to get frame 001 from each camera
        for camera in ['A', 'B', 'C', 'D']:
            frame_path = get_side_angle_frame(side_folder, camera, frame_num=1)
            if frame_path:
                side_images[camera] = frame_path
            else:
                # If frame 001 doesn't exist, this dish is incomplete
                exclusion_reasons['missing_side_angles'] += 1
                is_valid = False
                break
        
        if not is_valid:
            continue
        
        # --- ALL CHECKS PASSED: Copy files and record ---
        try:
            # Copy overhead images
            dst_rgb = os.path.join(OUTPUT_OVERHEAD_RGB, f"{dish_id}.png")
            dst_depth_raw = os.path.join(OUTPUT_OVERHEAD_DEPTH, f"{dish_id}.png")
            dst_depth_color = os.path.join(OUTPUT_OVERHEAD_DEPTH_COLOR, f"{dish_id}.png")
            
            shutil.copy2(rgb_path, dst_rgb)
            shutil.copy2(depth_raw_path, dst_depth_raw)
            shutil.copy2(depth_color_path, dst_depth_color)
            
            image_counts['overhead_rgb'] += 1
            image_counts['overhead_depth_raw'] += 1
            image_counts['overhead_depth_color'] += 1
            
            # Copy side angle images
            output_side_dirs = {'A': OUTPUT_SIDE_A, 'B': OUTPUT_SIDE_B, 
                               'C': OUTPUT_SIDE_C, 'D': OUTPUT_SIDE_D}
            
            for camera, src_path in side_images.items():
                dst_path = os.path.join(output_side_dirs[camera], f"{dish_id}.jpeg")
                shutil.copy2(src_path, dst_path)
                image_counts[f'side_camera_{camera.lower()}'] += 1
            
            # Generate multi-label target
            ingredient_labels = get_multi_label_target(dish_id, ingredients_df, ingredient_vocab)
            
            # Build record
            record = row.to_dict()
            record['overhead_rgb'] = f"overhead/rgb/{dish_id}.png"
            record['overhead_depth_raw'] = f"overhead/depth_raw/{dish_id}.png"
            record['overhead_depth_color'] = f"overhead/depth_color/{dish_id}.png"
            record['side_camera_a'] = f"side_angles/camera_A/{dish_id}.jpeg"
            record['side_camera_b'] = f"side_angles/camera_B/{dish_id}.jpeg"
            record['side_camera_c'] = f"side_angles/camera_C/{dish_id}.jpeg"
            record['side_camera_d'] = f"side_angles/camera_D/{dish_id}.jpeg"
            record['ingredient_label_indices'] = json.dumps([i for i, v in enumerate(ingredient_labels) if v == 1])
            record['num_ingredients'] = sum(ingredient_labels)
            
            valid_records.append(record)
            
        except Exception as e:
            exclusion_reasons['corrupt_images'] += 1
            print(f"\n    Warning: Error processing {dish_id}: {e}")
            continue
    
    exclusion_reasons['total_excluded'] = len(nutrition_df) - len(valid_records)
    
    # =========================================================================
    # 6. SAVE OUTPUT AND GENERATE REPORT
    # =========================================================================
    print("\n[6/6] Saving outputs and generating statistics report...")
    
    # Save aligned metadata
    clean_df = pd.DataFrame(valid_records)
    clean_df.to_csv(OUTPUT_METADATA_CSV, index=False)
    
    # Save ingredient label vocabulary
    ingredient_output = {
        'vocabulary': ingredient_vocab,
        'vocabulary_size': len(ingredient_vocab),
        'index_to_name': {v: k for k, v in ingredient_vocab.items()}
    }
    with open(OUTPUT_INGREDIENTS_JSON, 'w', encoding='utf-8') as f:
        json.dump(ingredient_output, f, indent=2)
    
    # Compute final statistics
    final_stats = {
        'total_valid_dishes': len(valid_records),
        'total_images': sum(image_counts.values()),
        'unique_ingredients': clean_df['num_ingredients'].max() if len(clean_df) > 0 else 0,
        **image_counts,
        'nutrition_stats': {}
    }
    
    # Recalculate stats only on included data
    if len(clean_df) > 0:
        # Count unique ingredients actually used
        all_indices = set()
        for indices_json in clean_df['ingredient_label_indices']:
            all_indices.update(json.loads(indices_json))
        final_stats['unique_ingredients'] = len(all_indices)
        
        for col in ['calories', 'mass', 'fat', 'carb', 'protein']:
            if col in clean_df.columns:
                final_stats['nutrition_stats'][col] = {
                    'min': float(clean_df[col].min()),
                    'max': float(clean_df[col].max()),
                    'mean': float(clean_df[col].mean()),
                    'median': float(clean_df[col].median()),
                    'std': float(clean_df[col].std())
                }
    
    # Generate statistics report
    generate_statistics_report(initial_stats, final_stats, exclusion_reasons, OUTPUT_STATS_MD)
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("] PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"\n  Original Records:     {len(nutrition_df):,}")
    print(f"  Valid Dishes:         {len(valid_records):,}")
    print(f"  Excluded:             {exclusion_reasons['total_excluded']:,}")
    print(f"  Retention Rate:       {len(valid_records)/len(nutrition_df)*100:.1f}%")
    print(f"\n  Output Location:      {OUTPUT_DIR}")
    print(f"  Statistics Report:    {OUTPUT_STATS_MD}")
    print("=" * 60)


if __name__ == "__main__":
    main()