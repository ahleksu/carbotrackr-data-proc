"""
CarboTrackr Training Script v2.0
================================
Production training pipeline using PyTorch Lightning.

Key Changes v2.0:
    - EfficientNetV2-B0 via timm (7.1M params, thesis-aligned)
    - Focal Loss for class-imbalanced multi-label classification
    - MixUp augmentation for small dataset regularization
    - Gradient clipping for training stability
    - Label smoothing support

Usage:
    python train.py
    python train.py --config configs/config.yaml

Hardware Target: Intel i7 (11th Gen), 32GB RAM, NVIDIA RTX GPU
"""

import argparse
from pathlib import Path

import torch
import pytorch_lightning as pl
import yaml

# Enable Tensor Cores for faster training on RTX GPUs
# This trades off a small amount of precision for significant speedup
torch.set_float32_matmul_precision('medium')
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger

from src.dataset import Nutrition5kDataModule
from src.model import CarboNet


def load_config(config_path: str | Path) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train(config_path: str = "configs/config.yaml") -> None:
    """
    Main training function.
    
    Args:
        config_path: Path to YAML configuration file
    """
    # =========================================================================
    # Load Configuration
    # =========================================================================
    config = load_config(config_path)
    
    # Extract config sections
    data_config = config.get("data", {})
    training_config = config.get("training", {})
    hardware_config = config.get("hardware", {})
    splits_config = config.get("splits", {})
    loss_config = config.get("loss_weights", {})
    model_config = config.get("model", {})
    output_config = config.get("output", {})
    augmentation_config = config.get("augmentation", {}).get("train", {})
    
    # Set seed for reproducibility
    seed = training_config.get("seed", 42)
    pl.seed_everything(seed, workers=True)
    
    # Create output directories
    checkpoints_dir = Path(output_config.get("checkpoints_dir", "./checkpoints"))
    logs_dir = Path(output_config.get("logs_dir", "./logs"))
    checkpoints_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    
    # =========================================================================
    # Initialize DataModule (with MixUp support)
    # =========================================================================
    print("=" * 60)
    print("CarboTrackr Training Pipeline v2.0")
    print("=" * 60)
    
    # Get MixUp alpha from augmentation config
    mixup_alpha = augmentation_config.get("mixup_alpha", 0.2)
    
    datamodule = Nutrition5kDataModule(
        data_root=data_config.get("root_dir", "./processed_dataset"),
        metadata_file=data_config.get("metadata_file", "aligned_metadata.csv"),
        labels_file=data_config.get("labels_file", "ingredient_labels.json"),
        num_classes=data_config.get("num_classes", 209),
        image_size=data_config.get("image_size", 224),
        batch_size=training_config.get("batch_size", 32),
        num_workers=hardware_config.get("num_workers", 4),
        pin_memory=hardware_config.get("pin_memory", True),
        train_split=splits_config.get("train", 0.8),
        val_split=splits_config.get("val", 0.1),
        seed=seed,
        mixup_alpha=mixup_alpha  # MixUp augmentation
    )
    
    # Setup to get actual num_classes
    datamodule.setup()
    
    # =========================================================================
    # Initialize Model (EfficientNetV2-B0 with Focal Loss)
    # =========================================================================
    model = CarboNet(
        num_classes=datamodule.num_classes,
        num_nutrients=model_config.get("num_nutrition_outputs", 4),
        backbone_name=model_config.get("backbone", "tf_efficientnetv2_b0"),
        pretrained=model_config.get("pretrained", True),
        dropout_rate=model_config.get("dropout_rate", 0.2),
        learning_rate=training_config.get("learning_rate", 1e-3),
        weight_decay=training_config.get("weight_decay", 1e-5),
        loss_weights={
            "classification": loss_config.get("classification", 50.0),  # AGGRESSIVE
            "regression": loss_config.get("regression", 1.0)
        },
        # New v2.0 options
        use_focal_loss=model_config.get("use_focal_loss", True),
        focal_gamma=model_config.get("focal_gamma", 2.0),
        label_smoothing=model_config.get("label_smoothing", 0.0),  # DISABLED
        pos_weight=model_config.get("pos_weight", 10.0),  # Class imbalance weight
    )
    
    print(f"\nModel Configuration:")
    print(f"  - Backbone: {model_config.get('backbone', 'tf_efficientnetv2_b0')}")
    print(f"  - Num Classes: {datamodule.num_classes}")
    print(f"  - Learning Rate: {training_config.get('learning_rate', 3e-4)}")
    print(f"  - Batch Size: {training_config.get('batch_size', 32)}")
    print(f"  - Precision: {hardware_config.get('precision', '16-mixed')}")
    print(f"  - MixUp Alpha: {mixup_alpha}")
    print(f"  - Focal Loss: {model_config.get('use_focal_loss', True)}")
    print(f"  - Label Smoothing: {model_config.get('label_smoothing', 0.1)}")
    print(f"  - Classification Weight: {loss_config.get('classification', 20.0)}x")
    print(f"  - Pos Weight: {model_config.get('pos_weight', 8.0)}")
    print(f"  - Dropout Rate: {model_config.get('dropout_rate', 0.3)}")
    
    # =========================================================================
    # Callbacks
    # =========================================================================
    model_name = output_config.get("model_name", "carbonet")
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename=f"{model_name}-{{epoch:02d}}-{{val/loss:.4f}}",
        monitor="val/loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        verbose=True
    )
    
    # Save best model with fixed name for easy loading
    best_checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename=f"{model_name}-best",
        monitor="val/f1_macro",
        mode="max",
        save_top_k=1,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val/loss",
        patience=training_config.get("early_stopping_patience", 20),
        mode="min",
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    
    # =========================================================================
    # Logger
    # =========================================================================
    logger = TensorBoardLogger(
        save_dir=logs_dir,
        name=model_name,
        version=None  # Auto-increment version
    )
    
    # =========================================================================
    # Trainer (with gradient clipping for stability)
    # =========================================================================
    gradient_clip_val = training_config.get("gradient_clip_val", 1.0)
    
    trainer = pl.Trainer(
        accelerator=hardware_config.get("accelerator", "auto"),
        devices=hardware_config.get("devices", 1),
        precision=hardware_config.get("precision", "16-mixed"),
        max_epochs=training_config.get("max_epochs", 100),
        callbacks=[
            checkpoint_callback,
            best_checkpoint_callback,
            early_stop_callback,
            lr_monitor
        ],
        logger=logger,
        deterministic=True,
        log_every_n_steps=10,
        val_check_interval=1.0,
        enable_progress_bar=True,
        gradient_clip_val=gradient_clip_val,  # Gradient clipping for stability
    )
    
    # =========================================================================
    # Train
    # =========================================================================
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60 + "\n")
    
    trainer.fit(model, datamodule)
    
    # =========================================================================
    # Test
    # =========================================================================
    print("\n" + "=" * 60)
    print("Running Final Evaluation on Test Set...")
    print("=" * 60 + "\n")
    
    trainer.test(model, datamodule, ckpt_path="best")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nCheckpoints saved to: {checkpoints_dir}")
    print(f"TensorBoard logs: {logs_dir}")
    print(f"\nBest model: {checkpoints_dir / f'{model_name}-best.ckpt'}")
    print("\nKey v2.0 Improvements Applied:")
    print("  ✓ EfficientNetV2-B0 (7.1M params - thesis aligned)")
    print("  ✓ Focal Loss for class imbalance")
    print("  ✓ MixUp augmentation for small dataset")
    print("  ✓ Gradient clipping for stability")
    print("  ✓ Label smoothing regularization")
    print("\nTo view training logs:")
    print(f"  tensorboard --logdir={logs_dir}")
    print("\nTo start the API server:")
    print("  uvicorn api.main:app --host 0.0.0.0 --port 8000")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train CarboNet food recognition model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file"
    )
    
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
