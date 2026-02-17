"""
CarboTrackr Production Training Script v4.0
===========================================
Production-ready training pipeline with experiment tracking, observability,
and structured run management.

Features:
    - Unique run directories: runs/{YYYY-MM-DD}_{HH-MM-SS}_{MODE}/
    - Subdirectories: checkpoints/, logs/, config.yaml copy
    - TextLoggingCallback for structured logging
    - TensorBoard integration
    - Support for classification, regression, and combined modes
    - Differential learning rates (backbone vs head)
    - CosineAnnealingWarmRestarts scheduler

Usage:
    # Train classification model (ingredients)
    uv run python src/train.py --mode classification
    
    # Train regression model (nutrition)
    uv run python src/train.py --mode regression
    
    # Train combined model (legacy multi-task)
    uv run python src/train.py --mode combined
    
    # Custom config
    uv run python src/train.py --config configs/custom.yaml --mode classification

Hardware Target: Intel i7 (11th Gen), 32GB RAM, NVIDIA RTX GPU
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger

from src.dataset import Nutrition5kDataModule
from src.model import CarboNet, CarboNetClassifier, CarboNetRegressor
from src.utils.logger import TextLoggingCallback, get_logger

# Enable Tensor Cores for faster training on RTX GPUs
torch.set_float32_matmul_precision("medium")


# =============================================================================
# Configuration Management
# =============================================================================

def load_config(config_path: str | Path) -> dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_run_directory(
    base_dir: str | Path,
    mode: str,
) -> tuple[Path, Path, Path]:
    """
    Create unique run directory with subdirectories.
    
    Structure:
        runs/{YYYY-MM-DD}_{HH-MM-SS}_{MODE}/
        ├── checkpoints/
        ├── logs/
        └── config.yaml (copy)
    
    Args:
        base_dir: Base directory for runs (default: ./runs)
        mode: Training mode (classification, regression, combined)
        
    Returns:
        Tuple of (run_dir, checkpoints_dir, logs_dir)
    """
    base_dir = Path(base_dir)
    
    # Generate unique run name with timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{timestamp}_{mode}"
    
    run_dir = base_dir / run_name
    checkpoints_dir = run_dir / "checkpoints"
    logs_dir = run_dir / "logs"
    
    # Create directories
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    
    return run_dir, checkpoints_dir, logs_dir


def save_config_to_run(
    config: dict[str, Any],
    run_dir: Path,
    config_path: str | Path,
) -> None:
    """
    Save a copy of the configuration to the run directory.
    
    Args:
        config: Configuration dictionary
        run_dir: Run directory path
        config_path: Original config file path (for reference)
    """
    # Copy original config file
    config_path = Path(config_path)
    if config_path.exists():
        shutil.copy(config_path, run_dir / "config.yaml")
    
    # Also save resolved config (in case of overrides)
    with open(run_dir / "config_resolved.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


# =============================================================================
# Model Factory
# =============================================================================

def create_model(
    mode: str,
    config: dict[str, Any],
    num_classes: int,
) -> tuple[pl.LightningModule, str, str, str]:
    """
    Create model based on training mode.
    
    Args:
        mode: Training mode (classification, regression, combined)
        config: Configuration dictionary
        num_classes: Number of ingredient classes
        
    Returns:
        Tuple of (model, model_name, monitor_metric, monitor_mode)
    """
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    loss_config = config.get("loss_weights", {})
    optimizer_config = config.get("optimizer", {})
    
    # Get learning rate configuration
    learning_rate = training_config.get("learning_rate", 1e-3)
    weight_decay = optimizer_config.get("weight_decay", 1e-2)
    
    if mode == "classification":
        model = CarboNetClassifier(
            num_ingredients=num_classes,
            backbone_name=model_config.get("backbone", "tf_efficientnetv2_b0"),
            pretrained=model_config.get("pretrained", True),
            dropout_rate=model_config.get("dropout_rate", 0.3),
            learning_rate=learning_rate,
            pos_weight=model_config.get("pos_weight", 10.0),  # v4.1: Increased from 8.0
            use_focal_loss=model_config.get("use_focal_loss", True),
            focal_gamma=model_config.get("focal_gamma", 2.5),  # v4.1: Increased from 2.0
        )
        model_name = config.get("output", {}).get("model_name", "carbonet") + "-classifier"
        monitor_metric = "val/f1_macro"
        monitor_mode = "max"
        
    elif mode == "regression":
        # v4.1: Get regression-specific huber delta from config
        regression_config = training_config.get("regression", {})
        huber_delta = regression_config.get("huber_delta", 1.5)  # Reduced from 10.0
        
        model = CarboNetRegressor(
            num_nutrients=model_config.get("num_nutrition_outputs", 4),
            backbone_name=model_config.get("backbone", "tf_efficientnetv2_b0"),
            pretrained=model_config.get("pretrained", True),
            dropout_rate=model_config.get("dropout_rate", 0.3),
            learning_rate=learning_rate,
            huber_delta=huber_delta,
        )
        model_name = config.get("output", {}).get("model_name", "carbonet") + "-regressor"
        monitor_metric = "val/mae"
        monitor_mode = "min"
        
    else:  # combined (legacy multi-task)
        model = CarboNet(
            num_classes=num_classes,
            num_nutrients=model_config.get("num_nutrition_outputs", 4),
            backbone_name=model_config.get("backbone", "tf_efficientnetv2_b0"),
            pretrained=model_config.get("pretrained", True),
            dropout_rate=model_config.get("dropout_rate", 0.3),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            loss_weights={
                "classification": loss_config.get("classification", 20.0),
                "regression": loss_config.get("regression", 1.0),
            },
            use_focal_loss=model_config.get("use_focal_loss", True),
            focal_gamma=model_config.get("focal_gamma", 2.0),
            label_smoothing=model_config.get("label_smoothing", 0.1),
            pos_weight=model_config.get("pos_weight", 8.0),
        )
        model_name = config.get("output", {}).get("model_name", "carbonet")
        monitor_metric = "val/f1_macro"
        monitor_mode = "max"
    
    return model, model_name, monitor_metric, monitor_mode


# =============================================================================
# Callback Factory
# =============================================================================

def create_callbacks(
    checkpoints_dir: Path,
    logs_dir: Path,
    model_name: str,
    monitor_metric: str,
    monitor_mode: str,
    mode: str,
    training_config: dict[str, Any],
    nutrition_stats: dict[str, Any] | None = None,
) -> list:
    """
    Create training callbacks.
    
    Args:
        checkpoints_dir: Directory for checkpoints
        logs_dir: Directory for logs
        model_name: Model name for checkpoint filenames
        monitor_metric: Metric to monitor for best model
        monitor_mode: 'min' or 'max'
        mode: Training mode
        training_config: Training configuration dict with patience, min_delta etc
        nutrition_stats: Nutrition normalization stats for MAE logging
        
    Returns:
        List of callbacks
    """
    callbacks = []
    
    # Checkpoint by validation loss (save top 3)
    checkpoint_loss = ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename=f"{model_name}-{{epoch:02d}}-{{val/loss:.4f}}",
        monitor="val/loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        verbose=True,
        auto_insert_metric_name=False,
    )
    callbacks.append(checkpoint_loss)
    
    # Best model by primary metric
    checkpoint_best = ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename=f"{model_name}-best",
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=1,
        verbose=True,
        auto_insert_metric_name=False,
    )
    callbacks.append(checkpoint_best)
    
    # Early stopping with mode-specific settings
    # v4.1: Added min_delta to ignore small fluctuations (helps regression stability)
    early_stop_patience = training_config.get("early_stopping_patience", 20)
    early_stop_min_delta = training_config.get("early_stopping_min_delta", 0.001)
    
    # Override with mode-specific settings if available
    if mode == "regression":
        regression_config = training_config.get("regression", {})
        early_stop_patience = regression_config.get("early_stopping_patience", early_stop_patience)
        early_stop_min_delta = regression_config.get("early_stopping_min_delta", early_stop_min_delta)
    
    early_stop = EarlyStopping(
        monitor="val/loss",
        patience=early_stop_patience,
        min_delta=early_stop_min_delta,
        mode="min",
        verbose=True,
    )
    callbacks.append(early_stop)
    
    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    callbacks.append(lr_monitor)
    
    # Text logging callback (production observability)
    text_logger = TextLoggingCallback(
        log_dir=logs_dir,
        log_name="training",
        mode=mode,
        nutrition_stats=nutrition_stats,
    )
    callbacks.append(text_logger)
    
    return callbacks


# =============================================================================
# Main Training Function
# =============================================================================

def train(
    config_path: str = "configs/config.yaml",
    mode: str = "combined",
) -> None:
    """
    Main training function with production experiment tracking.
    
    Args:
        config_path: Path to YAML configuration file
        mode: Training mode - 'classification', 'regression', or 'combined'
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
    output_config = config.get("output", {})
    augmentation_config = config.get("augmentation", {}).get("train", {})
    
    # Set seed for reproducibility
    seed = training_config.get("seed", 42)
    pl.seed_everything(seed, workers=True)
    
    # =========================================================================
    # Create Run Directory
    # =========================================================================
    runs_base_dir = output_config.get("runs_dir", "./runs")
    run_dir, checkpoints_dir, logs_dir = create_run_directory(runs_base_dir, mode)
    
    # Save configuration to run directory
    save_config_to_run(config, run_dir, config_path)
    
    # Setup main logger
    logger = get_logger("carbotrackr", logs_dir)
    
    # =========================================================================
    # Log Training Start
    # =========================================================================
    logger.info("=" * 70)
    logger.info(f"CarboTrackr Training Pipeline v4.0 - Mode: {mode.upper()}")
    logger.info("=" * 70)
    logger.info(f"Run Directory: {run_dir}")
    logger.info(f"Config: {config_path}")
    logger.info(f"Seed: {seed}")
    
    # =========================================================================
    # Initialize DataModule
    # =========================================================================
    mixup_alpha = augmentation_config.get("mixup_alpha", 0.2)
    model_config = config.get("model", {})
    
    # v4.1: Enable weighted sampling for classification mode
    use_weighted_sampling = (
        mode == "classification" and 
        model_config.get("use_weighted_sampling", False)
    )
    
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
        mixup_alpha=mixup_alpha,
        use_weighted_sampling=use_weighted_sampling,
    )
    
    # Setup to get actual num_classes and nutrition stats
    datamodule.setup()
    nutrition_stats = datamodule.get_nutrition_stats()
    
    logger.info(f"Dataset loaded: {datamodule.num_classes} ingredient classes")
    logger.info(f"MixUp Alpha: {mixup_alpha}")
    if use_weighted_sampling:
        logger.info("Weighted Sampling: ENABLED (class-balanced)")
    
    # =========================================================================
    # Initialize Model
    # =========================================================================
    model, model_name, monitor_metric, monitor_mode = create_model(
        mode, config, datamodule.num_classes
    )
    
    logger.info(f"Model: {model_name}")
    logger.info(f"Monitor Metric: {monitor_metric} ({monitor_mode})")
    logger.info(f"Learning Rate: {training_config.get('learning_rate', 1e-3)}")
    logger.info(f"Batch Size: {training_config.get('batch_size', 32)}")
    
    # =========================================================================
    # Create Callbacks
    # =========================================================================
    callbacks = create_callbacks(
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        model_name=model_name,
        monitor_metric=monitor_metric,
        monitor_mode=monitor_mode,
        mode=mode,
        training_config=training_config,
        nutrition_stats=nutrition_stats,
    )
    
    # =========================================================================
    # TensorBoard Logger
    # =========================================================================
    tb_logger = TensorBoardLogger(
        save_dir=logs_dir,
        name="tensorboard",
        version=None,
    )
    
    # =========================================================================
    # Trainer
    # =========================================================================
    trainer = pl.Trainer(
        accelerator=hardware_config.get("accelerator", "auto"),
        devices=hardware_config.get("devices", 1),
        precision=hardware_config.get("precision", "16-mixed"),
        max_epochs=training_config.get("max_epochs", 150),
        callbacks=callbacks,
        logger=tb_logger,
        deterministic=True,
        log_every_n_steps=10,
        val_check_interval=1.0,
        enable_progress_bar=True,
        gradient_clip_val=training_config.get("gradient_clip_val", 0.5),
    )
    
    # =========================================================================
    # Train
    # =========================================================================
    logger.info("=" * 70)
    logger.info("Starting Training...")
    logger.info("=" * 70)
    
    trainer.fit(model, datamodule)
    
    # =========================================================================
    # Test
    # =========================================================================
    logger.info("=" * 70)
    logger.info("Running Final Evaluation on Test Set...")
    logger.info("=" * 70)
    
    trainer.test(model, datamodule, ckpt_path="best")
    
    # =========================================================================
    # Summary
    # =========================================================================
    logger.info("=" * 70)
    logger.info("Training Complete!")
    logger.info("=" * 70)
    logger.info(f"Run Directory: {run_dir}")
    logger.info(f"Checkpoints: {checkpoints_dir}")
    logger.info(f"Best Model: {checkpoints_dir / f'{model_name}-best.ckpt'}")
    logger.info(f"TensorBoard Logs: {logs_dir / 'tensorboard'}")
    
    if mode == "classification":
        logger.info("")
        logger.info("✓ Classification Model (Ingredients) Trained!")
        logger.info("  Next: Train regression model with --mode regression")
    elif mode == "regression":
        logger.info("")
        logger.info("✓ Regression Model (Nutrition) Trained!")
        logger.info("  Next: Update API to load both models")
    
    logger.info("")
    logger.info("To view training logs:")
    logger.info(f"  tensorboard --logdir={logs_dir / 'tensorboard'}")
    logger.info("")
    logger.info("To start the API server:")
    logger.info("  uvicorn api.main:app --host 0.0.0.0 --port 8000")


# =============================================================================
# CLI Entry Point
# =============================================================================

def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train CarboNet food recognition model (Production)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="combined",
        choices=["classification", "regression", "combined"],
        help="Training mode: 'classification' (ingredients), 'regression' (nutrition), or 'combined' (multi-task)",
    )
    
    args = parser.parse_args()
    train(args.config, args.mode)


if __name__ == "__main__":
    main()
