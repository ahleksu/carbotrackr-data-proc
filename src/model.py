"""
CarboNet: Multi-Head Food Recognition Model
============================================
EfficientNetV2-S backbone with dual prediction heads for:
- Multi-label ingredient classification (BCEWithLogitsLoss)
- Nutritional value regression (MSELoss)

Uses official PyTorch/torchvision EfficientNetV2 implementation.

Reference:
    Tan, M., & Le, Q. (2021). EfficientNetV2: Smaller Models and Faster Training. ICML.
    PyTorch docs: https://pytorch.org/vision/main/models/efficientnetv2.html
"""

from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import MeanAbsoluteError
from torchmetrics.classification import MultilabelF1Score
from torchvision import models
from torchvision.models import (
    EfficientNet_V2_S_Weights,
    EfficientNet_V2_M_Weights,
    EfficientNet_V2_L_Weights,
)


# Mapping of backbone names to torchvision models and their feature dimensions
BACKBONE_CONFIG = {
    "efficientnet_v2_s": {
        "model_fn": models.efficientnet_v2_s,
        "weights": EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        "feature_dim": 1280,
    },
    "efficientnet_v2_m": {
        "model_fn": models.efficientnet_v2_m,
        "weights": EfficientNet_V2_M_Weights.IMAGENET1K_V1,
        "feature_dim": 1280,
    },
    "efficientnet_v2_l": {
        "model_fn": models.efficientnet_v2_l,
        "weights": EfficientNet_V2_L_Weights.IMAGENET1K_V1,
        "feature_dim": 1280,
    },
}


class CarboNet(pl.LightningModule):
    """
    Multi-head neural network for food recognition.
    
    Architecture:
        EfficientNetV2-S (Backbone) - Official PyTorch/torchvision implementation
            │
            ├── Classifier Head → Sigmoid (Multi-label ingredients)
            │
            └── Regressor Head → ReLU (Nutrients: Cal, Fat, Carb, Protein)
    
    Args:
        num_classes: Number of ingredient classes (default: 209)
        num_nutrients: Number of nutrition outputs (default: 4)
        backbone_name: torchvision model name (default: 'efficientnet_v2_s')
            Options: 'efficientnet_v2_s', 'efficientnet_v2_m', 'efficientnet_v2_l'
        pretrained: Load ImageNet pretrained weights (default: True)
        dropout_rate: Dropout probability (default: 0.3)
        learning_rate: Initial learning rate (default: 1e-3)
        weight_decay: AdamW weight decay (default: 1e-5)
        loss_weights: Dict with 'classification' and 'regression' weights
        
    Example:
        >>> model = CarboNet(num_classes=209, learning_rate=1e-3)
        >>> trainer = pl.Trainer(max_epochs=100)
        >>> trainer.fit(model, datamodule)
    """
    
    def __init__(
        self,
        num_classes: int = 209,
        num_nutrients: int = 4,
        backbone_name: str = "efficientnet_v2_s",
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        loss_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        
        # Default loss weights
        self.loss_weights = loss_weights or {
            "classification": 1.0,
            "regression": 0.5
        }
        
        # =====================================================================
        # Backbone: EfficientNetV2 Feature Extractor (Official PyTorch)
        # =====================================================================
        if backbone_name not in BACKBONE_CONFIG:
            raise ValueError(
                f"Unknown backbone: {backbone_name}. "
                f"Available: {list(BACKBONE_CONFIG.keys())}"
            )
        
        config = BACKBONE_CONFIG[backbone_name]
        weights = config["weights"] if pretrained else None
        
        # Load the official torchvision EfficientNetV2 model
        backbone_model = config["model_fn"](weights=weights)
        
        # Extract features (remove classifier head)
        # EfficientNet structure: features -> avgpool -> classifier
        self.backbone = backbone_model.features
        self.avgpool = backbone_model.avgpool
        feature_dim = config["feature_dim"]  # 1280 for all EfficientNetV2 variants
        
        # =====================================================================
        # Head A: Multi-Label Ingredient Classifier
        # =====================================================================
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
            # Note: No Sigmoid here - using BCEWithLogitsLoss for numerical stability
        )
        
        # =====================================================================
        # Head B: Nutrition Regressor
        # =====================================================================
        self.regressor = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_nutrients),
            nn.ReLU(inplace=True)  # Nutrients are non-negative
        )
        
        # =====================================================================
        # Loss Functions
        # =====================================================================
        self.classification_loss = nn.BCEWithLogitsLoss()
        self.regression_loss = nn.MSELoss()
        
        # =====================================================================
        # Metrics
        # =====================================================================
        # F1-Score (Macro) for multi-label classification
        self.train_f1 = MultilabelF1Score(
            num_labels=num_classes, average="macro", threshold=0.5
        )
        self.val_f1 = MultilabelF1Score(
            num_labels=num_classes, average="macro", threshold=0.5
        )
        self.test_f1 = MultilabelF1Score(
            num_labels=num_classes, average="macro", threshold=0.5
        )
        
        # MAE for regression
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()
        self.test_mae = MeanAbsoluteError()
        
        # Initialize head weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize classifier and regressor weights with Kaiming initialization."""
        for module in [self.classifier, self.regressor]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(
                        layer.weight, mode="fan_out", nonlinearity="relu"
                    )
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Dictionary containing:
                - 'logits': Classification logits (B, num_classes)
                - 'nutrients': Predicted nutrients (B, num_nutrients)
        """
        # Extract features from backbone
        x = self.backbone(x)
        x = self.avgpool(x)
        features = torch.flatten(x, 1)
        
        # Classification head (logits for BCEWithLogitsLoss)
        logits = self.classifier(features)
        
        # Regression head (positive values via ReLU)
        nutrients = self.regressor(features)
        
        return {
            "logits": logits,
            "nutrients": nutrients
        }
    
    def predict_proba(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Inference method returning probabilities instead of logits.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Dictionary containing:
                - 'probabilities': Ingredient probabilities (B, num_classes)
                - 'nutrients': Predicted nutrients (B, num_nutrients)
        """
        outputs = self.forward(x)
        return {
            "probabilities": torch.sigmoid(outputs["logits"]),
            "nutrients": outputs["nutrients"]
        }
    
    def _compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute weighted multi-task loss.
        
        Formula: Total = w_cls * BCE(logits, ingredients) + w_reg * MSE(nutrients, targets)
        
        Args:
            outputs: Model predictions
            batch: Ground truth targets
            
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Classification loss (BCE with logits)
        cls_loss = self.classification_loss(
            outputs["logits"],
            batch["ingredients"]
        )
        
        # Regression loss (MSE)
        reg_loss = self.regression_loss(
            outputs["nutrients"],
            batch["nutrients"]
        )
        
        # Weighted sum
        total_loss = (
            self.loss_weights["classification"] * cls_loss +
            self.loss_weights["regression"] * reg_loss
        )
        
        return total_loss, {
            "cls_loss": cls_loss.detach(),
            "reg_loss": reg_loss.detach()
        }
    
    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Training step with metric logging."""
        outputs = self(batch["image"])
        loss, loss_dict = self._compute_loss(outputs, batch)
        
        # Update metrics
        probs = torch.sigmoid(outputs["logits"])
        self.train_f1.update(probs, batch["ingredients"].int())
        self.train_mae.update(outputs["nutrients"], batch["nutrients"])
        
        # Log losses
        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        self.log("train/cls_loss", loss_dict["cls_loss"], sync_dist=True)
        self.log("train/reg_loss", loss_dict["reg_loss"], sync_dist=True)
        
        return loss
    
    def on_train_epoch_end(self) -> None:
        """Log epoch-level training metrics."""
        self.log("train/f1_macro", self.train_f1.compute(), prog_bar=True)
        self.log("train/mae", self.train_mae.compute())
        self.train_f1.reset()
        self.train_mae.reset()
    
    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Validation step with metric logging."""
        outputs = self(batch["image"])
        loss, loss_dict = self._compute_loss(outputs, batch)
        
        # Update metrics
        probs = torch.sigmoid(outputs["logits"])
        self.val_f1.update(probs, batch["ingredients"].int())
        self.val_mae.update(outputs["nutrients"], batch["nutrients"])
        
        # Log losses
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/cls_loss", loss_dict["cls_loss"], sync_dist=True)
        self.log("val/reg_loss", loss_dict["reg_loss"], sync_dist=True)
        
        return loss
    
    def on_validation_epoch_end(self) -> None:
        """Log epoch-level validation metrics."""
        self.log("val/f1_macro", self.val_f1.compute(), prog_bar=True)
        self.log("val/mae", self.val_mae.compute(), prog_bar=True)
        self.val_f1.reset()
        self.val_mae.reset()
    
    def test_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Test step with comprehensive metric logging."""
        outputs = self(batch["image"])
        loss, loss_dict = self._compute_loss(outputs, batch)
        
        # Update metrics
        probs = torch.sigmoid(outputs["logits"])
        self.test_f1.update(probs, batch["ingredients"].int())
        self.test_mae.update(outputs["nutrients"], batch["nutrients"])
        
        # Log losses
        self.log("test/loss", loss, sync_dist=True)
        self.log("test/cls_loss", loss_dict["cls_loss"], sync_dist=True)
        self.log("test/reg_loss", loss_dict["reg_loss"], sync_dist=True)
        
        return loss
    
    def on_test_epoch_end(self) -> None:
        """Log final test metrics."""
        self.log("test/f1_macro", self.test_f1.compute())
        self.log("test/mae", self.test_mae.compute())
        self.test_f1.reset()
        self.test_mae.reset()
    
    def configure_optimizers(self) -> dict[str, Any]:
        """
        Configure AdamW optimizer with CosineAnnealing scheduler.
        
        Returns:
            Optimizer configuration dictionary
        """
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs if self.trainer else 100,
            eta_min=1e-7
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "monitor": "val/loss"
            }
        }
