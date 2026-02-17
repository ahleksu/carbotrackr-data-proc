"""
Nutrition5k Dataset Module v3.0
===============================
PyTorch Lightning DataModule for the CarboTrackr food recognition dataset.

Handles:
- Loading aligned_metadata.csv with nutrition and ingredient labels
- Train/Val/Test splits (80/10/10)
- Production-grade Albumentations augmentation pipeline
- MixUp augmentation for regularization
- Efficient data loading optimized for i7 + NVIDIA GPU

Key Changes v3.0:
    - Refactored to use src.augmentation module
    - Production-grade augmentation pipeline
    - Configurable augmentation parameters
    - Improved logging and observability

Key Changes v2.0:
    - Added CoarseDropout (CutOut-style) augmentation
    - Enhanced color augmentation for food images
    - MixUp support via collate function
    - Improved normalization handling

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
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# Import from new augmentation module
from src.augmentation import get_train_transforms, get_val_transforms


# =============================================================================
# MixUp Augmentation for Small Datasets
# =============================================================================

def mixup_data(
    images: torch.Tensor,
    ingredients: torch.Tensor,
    nutrients: torch.Tensor,
    alpha: float = 0.2
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply MixUp augmentation to a batch.
    
    MixUp creates virtual training examples by linearly interpolating
    between pairs of examples. This is particularly effective for
    small datasets as it expands the training distribution.
    
    Reference:
        Zhang et al. (2018). mixup: Beyond Empirical Risk Minimization. ICLR.
    
    Args:
        images: Batch of images (B, C, H, W)
        ingredients: Batch of ingredient labels (B, num_classes)
        nutrients: Batch of nutrition values (B, 4)
        alpha: Beta distribution parameter (default: 0.2)
        
    Returns:
        Tuple of mixed (images, ingredients, nutrients)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = images.size(0)
    index = torch.randperm(batch_size)
    
    # Mix images
    mixed_images = lam * images + (1 - lam) * images[index, :]
    
    # Mix labels (for multi-label, we interpolate the binary vectors)
    mixed_ingredients = lam * ingredients + (1 - lam) * ingredients[index, :]
    
    # Mix regression targets
    mixed_nutrients = lam * nutrients + (1 - lam) * nutrients[index, :]
    
    return mixed_images, mixed_ingredients, mixed_nutrients


def mixup_collate_fn(batch: list[dict], alpha: float = 0.2) -> dict[str, torch.Tensor]:
    """
    Custom collate function that applies MixUp augmentation.
    
    Args:
        batch: List of sample dictionaries
        alpha: MixUp alpha parameter
        
    Returns:
        Batched dictionary with MixUp applied
    """
    # Stack batch items
    images = torch.stack([item["image"] for item in batch])
    ingredients = torch.stack([item["ingredients"] for item in batch])
    nutrients = torch.stack([item["nutrients"] for item in batch])
    dish_ids = [item["dish_id"] for item in batch]
    
    # Apply MixUp (only during training, controlled by alpha > 0)
    if alpha > 0:
        images, ingredients, nutrients = mixup_data(
            images, ingredients, nutrients, alpha
        )
    
    return {
        "image": images,
        "ingredients": ingredients,
        "nutrients": nutrients,
        "dish_id": dish_ids
    }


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
        transform: Albumentations transform pipeline (from src.augmentation)
        image_column: Column name for image path in metadata
        nutrition_stats: Dict with 'mean' and 'std' for normalization (optional)
        
    Example:
        >>> from src.augmentation import get_train_transforms
        >>> transform = get_train_transforms(image_size=224)
        >>> dataset = Nutrition5kDataset(df, Path("./processed_dataset"), 209, transform)
        >>> sample = dataset[0]
        >>> sample["image"].shape
        torch.Size([3, 224, 224])
    """
    
    # Column names for nutrition targets
    NUTRITION_COLUMNS = ["calories", "fat", "carb", "protein"]
    
    # Default nutrition statistics (computed from typical Nutrition5k values)
    # These normalize values to roughly [0, 1] range for better gradient flow
    DEFAULT_NUTRITION_STATS = {
        "mean": np.array([250.0, 15.0, 25.0, 15.0], dtype=np.float32),  # cal, fat, carb, protein
        "std": np.array([200.0, 15.0, 20.0, 12.0], dtype=np.float32),
    }
    
    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path,
        num_classes: int,
        transform: A.Compose | None = None,
        image_column: str = "overhead_rgb",
        nutrition_stats: dict | None = None,
        normalize_nutrition: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.num_classes = num_classes
        self.transform = transform
        self.image_column = image_column
        self.normalize_nutrition = normalize_nutrition
        
        # Set nutrition normalization stats
        if nutrition_stats is not None:
            self.nutrition_mean = np.array(nutrition_stats["mean"], dtype=np.float32)
            self.nutrition_std = np.array(nutrition_stats["std"], dtype=np.float32)
        else:
            self.nutrition_mean = self.DEFAULT_NUTRITION_STATS["mean"]
            self.nutrition_std = self.DEFAULT_NUTRITION_STATS["std"]
    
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
                - 'nutrients': Nutrition values (4,) [cal, fat, carb, protein] - normalized if enabled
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
        
        # Nutrition regression targets (normalized for balanced gradients)
        nutrients = np.array([
            row["calories"],
            row["fat"],
            row["carb"],
            row["protein"]
        ], dtype=np.float32)
        
        # Normalize nutrition values to similar scale as classification outputs
        if self.normalize_nutrition:
            nutrients = (nutrients - self.nutrition_mean) / (self.nutrition_std + 1e-8)
        
        return {
            "image": image,
            "ingredients": torch.tensor(ingredients, dtype=torch.float32),
            "nutrients": torch.tensor(nutrients, dtype=torch.float32),
            "dish_id": row["dish_id"]
        }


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
        mixup_alpha: MixUp augmentation alpha (default: 0.2, 0 to disable)
        
    Example:
        >>> dm = Nutrition5kDataModule(data_root="./processed_dataset", mixup_alpha=0.2)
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
        seed: int = 42,
        mixup_alpha: float = 0.2,  # MixUp augmentation
        use_weighted_sampling: bool = False,  # v4.1: Class-balanced sampling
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
        self.mixup_alpha = mixup_alpha
        self.use_weighted_sampling = use_weighted_sampling  # v4.1: For class imbalance
        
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
        # Compute Nutrition Statistics from Training Data
        # =====================================================================
        # Calculate mean and std from training set only (avoid data leakage)
        nutrition_cols = Nutrition5kDataset.NUTRITION_COLUMNS
        train_nutrition = train_df[nutrition_cols].values.astype(np.float32)
        
        self.nutrition_stats = {
            "mean": train_nutrition.mean(axis=0),
            "std": train_nutrition.std(axis=0) + 1e-8,  # Avoid division by zero
        }
        
        print(f"Nutrition stats (train) - Mean: {self.nutrition_stats['mean']}, Std: {self.nutrition_stats['std']}")
        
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
                transform=train_transform,
                nutrition_stats=self.nutrition_stats,
                normalize_nutrition=True,
            )
            
            self.val_dataset = Nutrition5kDataset(
                df=val_df,
                data_root=self.data_root,
                num_classes=self.num_classes,
                transform=val_transform,
                nutrition_stats=self.nutrition_stats,
                normalize_nutrition=True,
            )
        
        if stage == "test" or stage is None:
            self.test_dataset = Nutrition5kDataset(
                df=test_df,
                data_root=self.data_root,
                num_classes=self.num_classes,
                transform=val_transform,
                nutrition_stats=self.nutrition_stats,
                normalize_nutrition=True,
            )
    
    def _compute_sample_weights(self) -> torch.Tensor:
        """
        Compute sample weights for WeightedRandomSampler based on ingredient frequency.
        
        Samples with rare ingredients get higher weights to ensure they're seen more often.
        This helps with the severe class imbalance in multi-label ingredient classification.
        
        Returns:
            Tensor of sample weights (one per training sample)
        """
        # Count ingredient frequencies in training set
        ingredient_counts = np.zeros(self.num_classes, dtype=np.float32)
        
        for idx in range(len(self.train_dataset)):
            row = self.train_dataset.df.iloc[idx]
            indices = ast.literal_eval(row["ingredient_label_indices"])
            for ing_idx in indices:
                if 0 <= ing_idx < self.num_classes:
                    ingredient_counts[ing_idx] += 1
        
        # Compute inverse frequency weights (add smoothing to avoid division by zero)
        # Rarer ingredients get higher weights
        ingredient_weights = 1.0 / (ingredient_counts + 1.0)
        ingredient_weights = ingredient_weights / ingredient_weights.sum() * self.num_classes
        
        # Compute sample weight as mean of its ingredient weights
        sample_weights = []
        for idx in range(len(self.train_dataset)):
            row = self.train_dataset.df.iloc[idx]
            indices = ast.literal_eval(row["ingredient_label_indices"])
            if indices:
                weight = np.mean([ingredient_weights[i] for i in indices if 0 <= i < self.num_classes])
            else:
                weight = 1.0
            sample_weights.append(weight)
        
        return torch.tensor(sample_weights, dtype=torch.float32)
    
    def train_dataloader(self) -> DataLoader:
        """
        Create training DataLoader with optional weighted sampling and MixUp.
        
        Weighted sampling helps with class imbalance by oversampling rare ingredients.
        """
        from functools import partial
        from torch.utils.data import WeightedRandomSampler
        
        # Use MixUp collate if alpha > 0
        collate_fn = None
        if self.mixup_alpha > 0:
            collate_fn = partial(mixup_collate_fn, alpha=self.mixup_alpha)
        
        # Use weighted sampling if enabled (improves rare ingredient recall)
        sampler = None
        shuffle = True
        if self.use_weighted_sampling:
            sample_weights = self._compute_sample_weights()
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            shuffle = False  # Sampler handles shuffling
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
            drop_last=True,  # Avoid batch norm issues with small last batch
            collate_fn=collate_fn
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
    
    def get_nutrition_stats(self) -> dict[str, np.ndarray]:
        """
        Get nutrition normalization statistics.
        
        Returns:
            Dict with 'mean' and 'std' arrays for [calories, fat, carb, protein]
        """
        if not hasattr(self, 'nutrition_stats') or self.nutrition_stats is None:
            raise RuntimeError("DataModule not set up. Call setup() first.")
        return self.nutrition_stats
    
    def denormalize_nutrition(self, normalized_values: torch.Tensor | np.ndarray) -> np.ndarray:
        """
        Convert normalized nutrition values back to original scale.
        
        Args:
            normalized_values: Normalized nutrition tensor/array (B, 4) or (4,)
            
        Returns:
            Denormalized values as numpy array with original units
                [calories (kcal), fat (g), carbs (g), protein (g)]
        """
        if not hasattr(self, 'nutrition_stats') or self.nutrition_stats is None:
            raise RuntimeError("DataModule not set up. Call setup() first.")
        
        if isinstance(normalized_values, torch.Tensor):
            normalized_values = normalized_values.cpu().numpy()
        
        mean = self.nutrition_stats["mean"]
        std = self.nutrition_stats["std"]
        
        return normalized_values * std + mean
    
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
