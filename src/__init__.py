"""
CarboTrackr ML Source Package
=============================
Production computer vision system for food recognition.

Modules:
    - model: CarboNet Lightning module (EfficientNetV2-B0)
    - dataset: Nutrition5k DataModule
"""

from src.model import CarboNet
from src.dataset import Nutrition5kDataModule

__all__ = ["CarboNet", "Nutrition5kDataModule"]
__version__ = "0.1.0"
