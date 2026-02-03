"""
Nutrition5k Dataset Module
==========================
PyTorch Lightning DataModule for the CarboTrackr food recognition dataset.

Handles:
- Loading aligned_metadata.csv with nutrition and ingredient labels
- Train/Val/Test splits (80/10/10)
- Albumentations-based augmentation pipeline
- Efficient data loading optimized for i7 + NVIDIA GPU

Reference:
    Thames, Q., et al. (2021). Nutrition5k: Towards Automatic Nutritional Understanding
    of Generic Food. CVPR.
"""

import ast
import json
from pathlib import Path
from typing import Any, Callable

import albumentations as A
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class Nutrition5kDataset(Dataset):
    """
    PyTorch Dataset for Nutrition5k food images.
    
    Loads RGB images with corresponding:
    - Multi-label ingredient targets (binary vector)
    - Nutrition regression targets (calories, fat, carb, protein)
    
    Args:
        df: DataFrame with metadata (image paths, nutrition values, ingredient indices)
        data_root: Root directory containing processed images
        num_classes: Total number of ingredient classes
        transform: Albumentations transform pipeline
        image_column: Column name for image path in metadata
        
    Example:
        >>> dataset = Nutrition5kDataset(df, Path("./processed_dataset"), 209, transform)
        >>> sample = dataset[0]
        >>> sample["image"].shape
        torch.Size([3, 224, 224])
    """
    
    # Column names for nutrition targets
    NUTRITION_COLUMNS = ["calories", "fat", "carb", "protein"]
    
    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path,
        num_classes: int,
        transform: A.Compose | None = None,
        image_column: str = "overhead_rgb"
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.num_classes = num_classes
        self.transform = transform
        self.image_column = image_column
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.df)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Load and preprocess a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing:
                - 'image': Preprocessed image tensor (C, H, W)
                - 'ingredients': Multi-label binary vector (num_classes,)
                - 'nutrients': Nutrition values (4,) [cal, fat, carb, protein]
                - 'dish_id': Unique dish identifier
        """
        row = self.df.iloc[idx]
        
        # =====================================================================
        # Load and Transform Image
        # =====================================================================
        img_path = self.data_root / row[self.image_column]
        image = np.array(Image.open(img_path).convert("RGB"))
        
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        
        # =====================================================================
        # Prepare Targets
        # =====================================================================
        # Multi-label ingredient encoding
        ingredient_indices = ast.literal_eval(row["ingredient_label_indices"])
        ingredients = np.zeros(self.num_classes, dtype=np.float32)
        for idx_ing in ingredient_indices:
            if 0 <= idx_ing < self.num_classes:
                ingredients[idx_ing] = 1.0
        
        # Nutrition regression targets
        nutrients = np.array([
            row["calories"],
            row["fat"],
            row["carb"],
            row["protein"]
        ], dtype=np.float32)
        
        return {
            "image": image,
            "ingredients": torch.tensor(ingredients, dtype=torch.float32),
            "nutrients": torch.tensor(nutrients, dtype=torch.float32),
            "dish_id": row["dish_id"]
        }


def get_train_transforms(
    image_size: int = 224,
    mean: list[float] = [0.485, 0.456, 0.406],
    std: list[float] = [0.229, 0.224, 0.225]
) -> A.Compose:
    """
    Create training augmentation pipeline.
    
    Includes:
    - Resize to target size
    - ShiftScaleRotate for geometric augmentation
    - Horizontal flip
    - Color jitter (brightness/contrast)
    - ImageNet normalization
    
    Args:
        image_size: Target image dimension (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        
    Returns:
        Albumentations Compose pipeline
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            scale=(0.9, 1.1),
            rotate=(-15, 15),
            p=0.5
        ),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.3
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3
        ),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.2),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])


def get_val_transforms(
    image_size: int = 224,
    mean: list[float] = [0.485, 0.456, 0.406],
    std: list[float] = [0.229, 0.224, 0.225]
) -> A.Compose:
    """
    Create validation/test transform pipeline.
    
    Only includes:
    - Resize to target size
    - ImageNet normalization
    
    Args:
        image_size: Target image dimension (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        
    Returns:
        Albumentations Compose pipeline
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])


class Nutrition5kDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for Nutrition5k dataset.
    
    Handles data loading, preprocessing, and train/val/test splitting
    with hardware optimizations for local training.
    
    Args:
        data_root: Path to processed_dataset directory
        metadata_file: Name of the aligned metadata CSV
        labels_file: Name of the ingredient labels JSON
        num_classes: Number of ingredient classes (default: 209)
        image_size: Target image size (default: 224)
        batch_size: Batch size for DataLoaders (default: 32)
        num_workers: Number of data loading workers (default: 4)
        pin_memory: Pin memory for faster GPU transfer (default: True)
        train_split: Training set proportion (default: 0.8)
        val_split: Validation set proportion (default: 0.1)
        seed: Random seed for reproducibility (default: 42)
        
    Example:
        >>> dm = Nutrition5kDataModule(data_root="./processed_dataset")
        >>> dm.setup()
        >>> train_loader = dm.train_dataloader()
    """
    
    def __init__(
        self,
        data_root: str | Path = "./processed_dataset",
        metadata_file: str = "aligned_metadata.csv",
        labels_file: str = "ingredient_labels.json",
        num_classes: int = 209,
        image_size: int = 224,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        train_split: float = 0.8,
        val_split: float = 0.1,
        seed: int = 42
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        
        self.data_root = Path(data_root)
        self.metadata_path = self.data_root / metadata_file
        self.labels_path = self.data_root / labels_file
        
        self.num_classes = num_classes
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = 1.0 - train_split - val_split
        self.seed = seed
        
        # Datasets (initialized in setup())
        self.train_dataset: Nutrition5kDataset | None = None
        self.val_dataset: Nutrition5kDataset | None = None
        self.test_dataset: Nutrition5kDataset | None = None
        
        # Ingredient vocabulary
        self.ingredient_vocab: dict[str, int] | None = None
        self.ingredient_names: dict[int, str] | None = None
    
    def prepare_data(self) -> None:
        """
        Verify data files exist.
        Called only on rank 0 in distributed training.
        """
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {self.metadata_path}\n"
                "Run the preprocessing pipeline first: python main.py"
            )
        
        if not self.labels_path.exists():
            raise FileNotFoundError(
                f"Labels file not found: {self.labels_path}\n"
                "Run the preprocessing pipeline first: python main.py"
            )
    
    def setup(self, stage: str | None = None) -> None:
        """
        Load data and create train/val/test splits.
        
        Args:
            stage: 'fit', 'validate', 'test', or 'predict'
        """
        # Load metadata
        df = pd.read_csv(self.metadata_path)
        
        # Load ingredient vocabulary
        with open(self.labels_path, "r") as f:
            labels_data = json.load(f)
        
        self.ingredient_vocab = labels_data["vocabulary"]
        self.ingredient_names = labels_data.get(
            "index_to_name",
            {str(v): k for k, v in self.ingredient_vocab.items()}
        )
        
        # Update num_classes from actual vocabulary
        actual_num_classes = len(self.ingredient_vocab)
        if actual_num_classes != self.num_classes:
            print(f"Updating num_classes: {self.num_classes} -> {actual_num_classes}")
            self.num_classes = actual_num_classes
        
        print(f"Loaded {len(df)} samples with {self.num_classes} ingredient classes")
        
        # =====================================================================
        # Train/Val/Test Split (80/10/10)
        # =====================================================================
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df,
            test_size=(self.val_split + self.test_split),
            random_state=self.seed
        )
        
        # Second split: val vs test
        relative_test_size = self.test_split / (self.val_split + self.test_split)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test_size,
            random_state=self.seed
        )
        
        print(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        # =====================================================================
        # Create Datasets with Transforms
        # =====================================================================
        train_transform = get_train_transforms(self.image_size)
        val_transform = get_val_transforms(self.image_size)
        
        if stage == "fit" or stage is None:
            self.train_dataset = Nutrition5kDataset(
                df=train_df,
                data_root=self.data_root,
                num_classes=self.num_classes,
                transform=train_transform
            )
            
            self.val_dataset = Nutrition5kDataset(
                df=val_df,
                data_root=self.data_root,
                num_classes=self.num_classes,
                transform=val_transform
            )
        
        if stage == "test" or stage is None:
            self.test_dataset = Nutrition5kDataset(
                df=test_df,
                data_root=self.data_root,
                num_classes=self.num_classes,
                transform=val_transform
            )
    
    def train_dataloader(self) -> DataLoader:
        """Create training DataLoader with shuffling."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
            drop_last=True  # Avoid batch norm issues with small last batch
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def test_dataloader(self) -> DataLoader:
        """Create test DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def get_ingredient_name(self, idx: int) -> str:
        """
        Get ingredient name from index.
        
        Args:
            idx: Ingredient index
            
        Returns:
            Ingredient name string
        """
        if self.ingredient_names is None:
            raise RuntimeError("DataModule not set up. Call setup() first.")
        return self.ingredient_names.get(str(idx), f"unknown_{idx}")
    
    def decode_ingredients(self, predictions: torch.Tensor, threshold: float = 0.5) -> list[list[str]]:
        """
        Decode predicted probabilities to ingredient names.
        
        Args:
            predictions: Probability tensor (B, num_classes)
            threshold: Classification threshold
            
        Returns:
            List of ingredient name lists for each sample
        """
        if self.ingredient_names is None:
            raise RuntimeError("DataModule not set up. Call setup() first.")
        
        binary_preds = (predictions > threshold).cpu().numpy()
        results = []
        
        for sample_preds in binary_preds:
            ingredient_indices = np.where(sample_preds)[0]
            ingredient_names = [
                self.get_ingredient_name(idx) for idx in ingredient_indices
            ]
            results.append(ingredient_names)
        
        return results
