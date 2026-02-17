"""
CarboTrackr ML Source Package
=============================
Production computer vision system for food recognition.

Modules:
    - model: CarboNet Lightning modules (Classifier, Regressor, Combined)
    - dataset: Nutrition5k DataModule
    - augmentation: Production-grade Albumentations pipelines
    - utils: Logging, callbacks, and experiment tracking

Usage:
    # Import models (requires torch)
    from src.model import CarboNet, CarboNetClassifier, CarboNetRegressor
    
    # Import data module (requires torch)
    from src.dataset import Nutrition5kDataModule
    
    # Import augmentation (lightweight, no torch required)
    from src.augmentation import get_train_transforms, get_val_transforms
"""

__version__ = "4.0.0"

# Lazy imports to avoid heavy torch loading on module import
__all__ = [
    # Models
    "CarboNet",
    "CarboNetClassifier",
    "CarboNetRegressor",
    # Data
    "Nutrition5kDataModule",
    # Augmentation
    "get_train_transforms",
    "get_val_transforms",
    "get_inference_transforms",
    "get_tta_transforms",
]


def __getattr__(name: str):
    """Lazy import to avoid loading torch on module import."""
    if name in ("CarboNet", "CarboNetClassifier", "CarboNetRegressor"):
        from src.model import CarboNet, CarboNetClassifier, CarboNetRegressor
        return {"CarboNet": CarboNet, "CarboNetClassifier": CarboNetClassifier, "CarboNetRegressor": CarboNetRegressor}[name]
    elif name == "Nutrition5kDataModule":
        from src.dataset import Nutrition5kDataModule
        return Nutrition5kDataModule
    elif name in ("get_train_transforms", "get_val_transforms", "get_inference_transforms", "get_tta_transforms"):
        from src.augmentation import get_train_transforms, get_val_transforms, get_inference_transforms, get_tta_transforms
        return {"get_train_transforms": get_train_transforms, "get_val_transforms": get_val_transforms, "get_inference_transforms": get_inference_transforms, "get_tta_transforms": get_tta_transforms}[name]
    raise AttributeError(f"module 'src' has no attribute '{name}'")
