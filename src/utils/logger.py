"""
CarboTrackr Production Logger
=============================
Custom logging utilities with dual console/file output and PyTorch Lightning callback.

Features:
- Configurable log levels
- Dual output: console (stdout) and rotating file
- Rich formatting with timestamps and module names
- PyTorch Lightning callback for structured training logs
- Thread-safe implementation

Usage:
    >>> from src.utils.logger import get_logger, TextLoggingCallback
    >>> logger = get_logger("train", log_dir="./runs/2024-01-01_12-00-00/logs")
    >>> logger.info("Training started")
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


# =============================================================================
# Logger Configuration
# =============================================================================

DEFAULT_LOG_FORMAT = (
    "[%(asctime)s] [%(levelname)-8s] [%(name)s] %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    log_dir: str | Path,
    log_name: str = "training",
    level: int = logging.INFO,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
) -> logging.Logger:
    """
    Setup logging with both console and file handlers.
    
    Args:
        log_dir: Directory to save log files
        log_name: Name of the logger (also used for log filename)
        level: Logging level (default: INFO)
        log_format: Log message format string
        date_format: Timestamp format string
        
    Returns:
        Configured logger instance
        
    Example:
        >>> logger = setup_logging("./runs/exp_001/logs", "training")
        >>> logger.info("Training started with batch_size=32")
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(log_name)
    logger.setLevel(level)
    
    # Prevent duplicate handlers
    if logger.handlers:
        logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(log_format, datefmt=date_format)
    
    # Console handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    log_file = log_dir / f"{log_name}.log"
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger


def get_logger(
    name: str = "carbotrackr",
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Get or create a logger instance.
    
    If log_dir is provided, sets up file logging. Otherwise, returns
    a console-only logger.
    
    Args:
        name: Logger name
        log_dir: Optional directory for file logging
        level: Logging level
        
    Returns:
        Logger instance
    """
    if log_dir is not None:
        return setup_logging(log_dir, name, level)
    
    # Console-only logger
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)
        )
        logger.addHandler(handler)
        logger.propagate = False
    
    return logger


# =============================================================================
# PyTorch Lightning Logging Callback
# =============================================================================

class TextLoggingCallback(Callback):
    """
    PyTorch Lightning Callback for structured text logging.
    
    Logs training progress to both console and file with formatted output:
    - Epoch start/end markers
    - Training/validation metrics summary
    - Best model tracking
    - Time elapsed per epoch
    
    Output Format:
        [Epoch 15] Train Loss: 0.025 | Val Loss: 0.030 | Val F1: 0.582 | Val MAE: 45.2 kCal
    
    Args:
        log_dir: Directory for log files
        log_name: Name of the log file (default: "training")
        mode: Training mode - 'classification', 'regression', or 'combined'
        nutrition_stats: Dict with 'mean' and 'std' for denormalizing MAE
        
    Example:
        >>> callback = TextLoggingCallback("./runs/exp_001/logs", mode="classification")
        >>> trainer = pl.Trainer(callbacks=[callback])
    """
    
    def __init__(
        self,
        log_dir: str | Path,
        log_name: str = "training",
        mode: str = "combined",
        nutrition_stats: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.log_dir = Path(log_dir)
        self.log_name = log_name
        self.mode = mode
        self.nutrition_stats = nutrition_stats
        
        # Will be initialized on training start
        self.logger: logging.Logger | None = None
        self.epoch_start_time: datetime | None = None
        self.best_val_loss: float = float("inf")
        self.best_val_f1: float = 0.0
        self.best_val_mae: float = float("inf")
    
    def setup(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        stage: str,
    ) -> None:
        """Initialize logger on training setup."""
        if stage == "fit":
            self.logger = setup_logging(self.log_dir, self.log_name)
            self.logger.info("=" * 70)
            self.logger.info("CarboTrackr Training Pipeline - Production Mode")
            self.logger.info("=" * 70)
            self.logger.info(f"Mode: {self.mode.upper()}")
            self.logger.info(f"Log Directory: {self.log_dir}")
            self.logger.info(f"Max Epochs: {trainer.max_epochs}")
            self.logger.info(f"Accelerator: {trainer.accelerator}")
            if hasattr(pl_module, "hparams"):
                lr = pl_module.hparams.get("learning_rate", "N/A")
                self.logger.info(f"Learning Rate: {lr}")
            self.logger.info("=" * 70)
    
    def on_train_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Record epoch start time."""
        self.epoch_start_time = datetime.now()
    
    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """
        Log formatted epoch summary after validation.
        
        Format:
            [Epoch 15] Train Loss: 0.025 | Val Loss: 0.030 | Val F1: 0.582 | Val MAE: 45.2 kCal
        """
        if self.logger is None or trainer.sanity_checking:
            return
        
        epoch = trainer.current_epoch
        metrics = trainer.callback_metrics
        
        # Calculate epoch duration
        duration = ""
        if self.epoch_start_time:
            elapsed = (datetime.now() - self.epoch_start_time).total_seconds()
            duration = f" ({elapsed:.1f}s)"
        
        # Build log message based on mode
        parts = [f"[Epoch {epoch:3d}]{duration}"]
        
        # Training loss
        train_loss = metrics.get("train/loss", None)
        if train_loss is not None:
            parts.append(f"Train Loss: {train_loss:.4f}")
        
        # Validation loss
        val_loss = metrics.get("val/loss", None)
        if val_loss is not None:
            parts.append(f"Val Loss: {val_loss:.4f}")
            # Track best
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
        
        # Mode-specific metrics
        if self.mode in ["classification", "combined"]:
            # F1 Score
            val_f1 = metrics.get("val/f1_macro", None)
            if val_f1 is not None:
                is_best = val_f1 > self.best_val_f1
                if is_best:
                    self.best_val_f1 = val_f1
                best_marker = " ★" if is_best else ""
                parts.append(f"Val F1: {val_f1:.4f}{best_marker}")
        
        if self.mode in ["regression", "combined"]:
            # MAE (denormalized to kCal if stats available)
            val_mae = metrics.get("val/mae", None)
            if val_mae is not None:
                is_best = val_mae < self.best_val_mae
                if is_best:
                    self.best_val_mae = val_mae
                best_marker = " ★" if is_best else ""
                
                # Denormalize MAE to kCal for calories (first nutrition value)
                if self.nutrition_stats is not None:
                    # MAE is in normalized space, multiply by std to get original scale
                    cal_std = self.nutrition_stats.get("std", [200.0])[0]
                    mae_kcal = float(val_mae) * cal_std
                    parts.append(f"Val MAE: {mae_kcal:.1f} kCal{best_marker}")
                else:
                    parts.append(f"Val MAE: {val_mae:.4f}{best_marker}")
        
        # Learning rate
        lr = metrics.get("lr-AdamW", metrics.get("lr", None))
        if lr is not None:
            parts.append(f"LR: {lr:.2e}")
        
        # Log the formatted message
        self.logger.info(" | ".join(parts))
    
    def on_train_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Log training completion summary."""
        if self.logger is None:
            return
        
        self.logger.info("=" * 70)
        self.logger.info("Training Complete!")
        self.logger.info("=" * 70)
        self.logger.info(f"Best Val Loss: {self.best_val_loss:.4f}")
        
        if self.mode in ["classification", "combined"]:
            self.logger.info(f"Best Val F1 (Macro): {self.best_val_f1:.4f}")
        
        if self.mode in ["regression", "combined"]:
            if self.nutrition_stats is not None:
                cal_std = self.nutrition_stats.get("std", [200.0])[0]
                mae_kcal = self.best_val_mae * cal_std
                self.logger.info(f"Best Val MAE: {mae_kcal:.1f} kCal")
            else:
                self.logger.info(f"Best Val MAE: {self.best_val_mae:.4f}")
        
        self.logger.info(f"Total Epochs: {trainer.current_epoch + 1}")
        self.logger.info("=" * 70)
    
    def on_exception(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        exception: BaseException,
    ) -> None:
        """Log exceptions during training."""
        if self.logger:
            self.logger.error(f"Training interrupted: {type(exception).__name__}: {exception}")
