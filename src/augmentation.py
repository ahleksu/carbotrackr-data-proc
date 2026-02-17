"""
CarboTrackr Production Augmentation Pipeline
============================================
Production-grade Albumentations transforms for food image recognition.

Design Principles:
- Strong augmentation for small datasets
- Food-specific color augmentations
- Regularization via CutOut/CoarseDropout
- ImageNet normalization for pretrained backbones

Augmentation Strategy:
    Training:
        1. Geometric: RandomRotate90, HorizontalFlip, VerticalFlip, ShiftScaleRotate
        2. Color: RandomBrightnessContrast, HueSaturationValue, ColorJitter
        3. Regularization: CoarseDropout (CutOut-style)
        4. Normalize: ImageNet statistics
        
    Validation/Test:
        1. Resize to target size
        2. Normalize: ImageNet statistics

Usage:
    >>> from src.augmentation import get_train_transforms, get_val_transforms
    >>> train_tfm = get_train_transforms(image_size=224, config=aug_config)
    >>> val_tfm = get_val_transforms(image_size=224)
"""

from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2


# =============================================================================
# ImageNet Normalization Statistics
# =============================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================================
# Default Augmentation Configuration
# =============================================================================

DEFAULT_TRAIN_CONFIG: dict[str, Any] = {
    # Geometric
    "horizontal_flip_prob": 0.5,
    "vertical_flip_prob": 0.3,
    "rotate90_prob": 0.3,
    "shift_limit": 0.15,
    "scale_limit": 0.15,
    "rotate_limit": 20,
    "shift_scale_rotate_prob": 0.7,
    # Color
    "brightness_limit": 0.25,
    "contrast_limit": 0.25,
    "brightness_contrast_prob": 0.5,
    "hue_shift_limit": 15,
    "sat_shift_limit": 25,
    "val_shift_limit": 15,
    "hsv_prob": 0.4,
    "color_jitter_prob": 0.3,
    # Regularization (CoarseDropout / CutOut)
    "coarse_dropout_prob": 0.3,
    "coarse_dropout_num_holes": (4, 8),
    "coarse_dropout_hole_size_ratio": (0.05, 0.15),
    # Noise & Blur
    "gauss_noise_prob": 0.2,
    "gauss_noise_std": (0.02, 0.08),
    "blur_prob": 0.1,
}


# =============================================================================
# Training Transforms
# =============================================================================

def get_train_transforms(
    image_size: int = 224,
    mean: list[float] = IMAGENET_MEAN,
    std: list[float] = IMAGENET_STD,
    config: dict[str, Any] | None = None,
) -> A.Compose:
    """
    Create production training augmentation pipeline.
    
    Implements a comprehensive augmentation strategy optimized for
    food image recognition with small datasets.
    
    Pipeline Stages:
        1. Resize - Ensure consistent input size
        2. Geometric - Spatial transformations
        3. Color - Photometric augmentations
        4. Regularization - CoarseDropout (CutOut)
        5. Noise - Gaussian noise for robustness
        6. Blur - Simulate out-of-focus images
        7. Normalize - ImageNet statistics
        8. ToTensor - Convert to PyTorch tensor
    
    Args:
        image_size: Target image dimension (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        config: Optional dict to override default augmentation parameters
        
    Returns:
        Albumentations Compose pipeline
        
    Example:
        >>> transform = get_train_transforms(224, config={"brightness_limit": 0.3})
        >>> augmented = transform(image=image)["image"]
    """
    # Merge with defaults
    cfg = DEFAULT_TRAIN_CONFIG.copy()
    if config:
        cfg.update(config)
    
    # Calculate hole sizes for CoarseDropout
    min_hole = int(image_size * cfg["coarse_dropout_hole_size_ratio"][0])
    max_hole = int(image_size * cfg["coarse_dropout_hole_size_ratio"][1])
    
    return A.Compose([
        # =================================================================
        # Stage 1: Resize
        # =================================================================
        A.Resize(image_size, image_size),
        
        # =================================================================
        # Stage 2: Geometric Augmentation
        # =================================================================
        # Random 90-degree rotations (food orientation varies)
        A.RandomRotate90(p=cfg["rotate90_prob"]),
        
        # Horizontal flip (very common for food images)
        A.HorizontalFlip(p=cfg["horizontal_flip_prob"]),
        
        # Vertical flip (less common but useful for overhead shots)
        A.VerticalFlip(p=cfg["vertical_flip_prob"]),
        
        # Affine transformations (shift, scale, rotate)
        A.ShiftScaleRotate(
            shift_limit=cfg["shift_limit"],
            scale_limit=cfg["scale_limit"],
            rotate_limit=cfg["rotate_limit"],
            border_mode=0,  # cv2.BORDER_CONSTANT
            p=cfg["shift_scale_rotate_prob"],
        ),
        
        # =================================================================
        # Stage 3: Color Augmentation (Food-specific)
        # =================================================================
        # Brightness and contrast (lighting variations)
        A.RandomBrightnessContrast(
            brightness_limit=cfg["brightness_limit"],
            contrast_limit=cfg["contrast_limit"],
            p=cfg["brightness_contrast_prob"],
        ),
        
        # Hue/Saturation/Value (color variations in food)
        A.HueSaturationValue(
            hue_shift_limit=cfg["hue_shift_limit"],
            sat_shift_limit=cfg["sat_shift_limit"],
            val_shift_limit=cfg["val_shift_limit"],
            p=cfg["hsv_prob"],
        ),
        
        # ColorJitter for additional color diversity
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=cfg["color_jitter_prob"],
        ),
        
        # =================================================================
        # Stage 4: Regularization (CoarseDropout / CutOut)
        # =================================================================
        # CutOut-style augmentation - masks random rectangular regions
        # Forces model to learn from partial information
        A.CoarseDropout(
            num_holes_range=cfg["coarse_dropout_num_holes"],
            hole_height_range=(min_hole, max_hole),
            hole_width_range=(min_hole, max_hole),
            p=cfg["coarse_dropout_prob"],
        ),
        
        # =================================================================
        # Stage 5: Noise (Robustness)
        # =================================================================
        A.GaussNoise(
            std_range=cfg["gauss_noise_std"],
            p=cfg["gauss_noise_prob"],
        ),
        
        # =================================================================
        # Stage 6: Blur (Simulates out-of-focus / motion blur)
        # =================================================================
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.MotionBlur(blur_limit=(3, 5)),
        ], p=cfg["blur_prob"]),
        
        # =================================================================
        # Stage 7: Normalize (ImageNet statistics)
        # =================================================================
        A.Normalize(mean=mean, std=std),
        
        # =================================================================
        # Stage 8: Convert to PyTorch Tensor
        # =================================================================
        ToTensorV2(),
    ])


# =============================================================================
# Validation / Test Transforms
# =============================================================================

def get_val_transforms(
    image_size: int = 224,
    mean: list[float] = IMAGENET_MEAN,
    std: list[float] = IMAGENET_STD,
) -> A.Compose:
    """
    Create validation/test transform pipeline.
    
    Minimal transforms for deterministic evaluation:
        1. Resize to target size
        2. Normalize with ImageNet statistics
        3. Convert to PyTorch tensor
    
    Args:
        image_size: Target image dimension (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        
    Returns:
        Albumentations Compose pipeline
        
    Example:
        >>> transform = get_val_transforms(224)
        >>> normalized = transform(image=image)["image"]
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


# =============================================================================
# Inference Transforms
# =============================================================================

def get_inference_transforms(
    image_size: int = 224,
    mean: list[float] = IMAGENET_MEAN,
    std: list[float] = IMAGENET_STD,
) -> A.Compose:
    """
    Create inference transform pipeline (alias for val transforms).
    
    Use this for production inference to ensure consistency.
    
    Args:
        image_size: Target image dimension (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        
    Returns:
        Albumentations Compose pipeline
    """
    return get_val_transforms(image_size, mean, std)


# =============================================================================
# Test-Time Augmentation (TTA)
# =============================================================================

def get_tta_transforms(
    image_size: int = 224,
    mean: list[float] = IMAGENET_MEAN,
    std: list[float] = IMAGENET_STD,
) -> list[A.Compose]:
    """
    Create Test-Time Augmentation (TTA) transform list.
    
    Returns multiple transform pipelines for TTA inference.
    Predictions from all transforms are averaged for final output.
    
    TTA Variants:
        1. Original (no augmentation)
        2. Horizontal flip
        3. Vertical flip
        4. Rotate 90°
        5. Rotate 180°
    
    Args:
        image_size: Target image dimension (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        
    Returns:
        List of Albumentations Compose pipelines
        
    Example:
        >>> tta_transforms = get_tta_transforms(224)
        >>> predictions = []
        >>> for tfm in tta_transforms:
        ...     aug_image = tfm(image=image)["image"]
        ...     pred = model(aug_image)
        ...     predictions.append(pred)
        >>> final_pred = torch.stack(predictions).mean(dim=0)
    """
    base_transforms = [
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]
    
    tta_list = [
        # Original (no augmentation)
        A.Compose(base_transforms),
        
        # Horizontal flip
        A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]),
        
        # Vertical flip
        A.Compose([
            A.Resize(image_size, image_size),
            A.VerticalFlip(p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]),
        
        # Rotate 90°
        A.Compose([
            A.Resize(image_size, image_size),
            A.Rotate(limit=(90, 90), p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]),
        
        # Rotate 180°
        A.Compose([
            A.Resize(image_size, image_size),
            A.Rotate(limit=(180, 180), p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]),
    ]
    
    return tta_list
