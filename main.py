import os
import shutil
import pandas as pd
from PIL import Image
from tqdm import tqdm

# --- CONFIGURATION ---
# Based on your screenshot structure
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_IMG_DIR = os.path.join(BASE_DIR, "archive", "imagery", "realsense_overhead")
METADATA_CSV = os.path.join(BASE_DIR, "archive", "dish_nutrition_values.csv")

# Output directories (Staging area for AWS)
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_dataset")
OUTPUT_IMG_DIR = os.path.join(OUTPUT_DIR, "overhead")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "aligned_metadata.csv")

def main():
    print(f"] Starting Preprocessing...")
    
    # 1. Load Metadata
    # We use dish_id as string to ensure matching with folder names
    df = pd.read_csv(METADATA_CSV, dtype={'dish_id': str})
    print(f"] Loaded Metadata: {len(df)} records.")

    # 2. Create Output Structure
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR) # Clean start
    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

    # 3. Filter & Verify
    valid_records = []
    
    # Get list of potential folders to avoid checking non-existent paths
    # (Optimized for speed)
    if not os.path.exists(RAW_IMG_DIR):
        print(f"Error: Could not find raw images at {RAW_IMG_DIR}")
        return

    print("] Scanning images and validating integrity...")
    
    # Iterate through the CSV
    for _, row in tqdm(df.iterrows(), total=len(df)):
        dish_id = row['dish_id']
        
        # Construct path: archive/imagery/realsense_overhead/<dish_id>/rgb.png
        # Note: Adjust 'rgb.png' if your filenames differ (e.g. overhead_rgb.png)
        src_img_path = os.path.join(RAW_IMG_DIR, dish_id, "rgb.png")
        
        if os.path.exists(src_img_path):
            try:
                # INTEGRITY CHECK: Try to open the image
                # This prevents training failures later on SageMaker
                with Image.open(src_img_path) as img:
                    img.verify() 
                
                # If valid, copy to staging folder
                # We flatten the structure: processed/overhead/<dish_id>.png
                # This is friendlier for AWS datasets than deeply nested folders
                dst_img_name = f"{dish_id}.png"
                dst_img_path = os.path.join(OUTPUT_IMG_DIR, dst_img_name)
                
                shutil.copy2(src_img_path, dst_img_path)
                
                # Update record with new relative path for training manifest
                row['image_path'] = dst_img_name
                valid_records.append(row)
                
            except (IOError, SyntaxError) as e:
                print(f"Corrupt image found: {dish_id} - {e}")
                continue

    # 4. Save Aligned Metadata
    clean_df = pd.DataFrame(valid_records)
    clean_df.to_csv(OUTPUT_CSV, index=False)
    
    print("-" * 30)
    print(f"] SUCCESS!")
    print(f"] Original Records: {len(df)}")
    print(f"] Valid Overhead Images: {len(clean_df)}")
    print(f"] Output Location: {OUTPUT_DIR}")
    print("-" * 30)

if __name__ == "__main__":
    main()