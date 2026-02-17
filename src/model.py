"""
CarboNet: Multi-Head Food Recognition Model
============================================
EfficientNetV2-B0 backbone with dual prediction heads for:
- Multi-label ingredient classification (Focal Loss for class imbalance)
- Nutritional value regression (Huber Loss for robustness)

Uses `timm` library for EfficientNetV2-B0 (exact Keras/TensorFlow architecture).

Key Architecture Changes (v2.0):
    - Switched from EfficientNetV2-S (21.5M params) to B0 (7.1M params)
    - B0 expects 224x224 input (matches our pipeline)
    - Added Focal Loss for handling 209-class imbalanced multi-label problem
    - Added Huber Loss for regression robustness

Decoupled Architecture (v3.0):
    - CarboNetClassifier: Dedicated ingredient classification model
    - CarboNetRegressor: Dedicated nutrition regression model
    - Solves "Regression Bully" problem where regression loss dominates training

Reference:
    Tan, M., & Le, Q. (2021). EfficientNetV2: Smaller Models and Faster Training. ICML.
    timm library: https://github.com/huggingface/pytorch-image-models
"""

from typing import Any

import pytorch_lightning as pl
import timm  # PyTorch Image Models - provides EfficientNetV2-B0
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import MeanAbsoluteError
from torchmetrics.classification import MultilabelF1Score


# =============================================================================
# Custom Loss Functions for Improved Training
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for multi-label classification with class imbalance.
    
    Addresses the extreme class imbalance in 209-ingredient classification
    by down-weighting easy examples and focusing on hard negatives.
    
    Formula: FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Reference:
        Lin et al. (2017). Focal Loss for Dense Object Detection. ICCV.
    
    Args:
        alpha: Balancing factor (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        pos_weight: Weight for positive class (handles class imbalance)
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(
        self, 
        alpha: float = 0.25, 
        gamma: float = 2.0,
        pos_weight: float = 10.0,
        num_classes: int = 209,
        reduction: str = 'mean'
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight_value = pos_weight
        self.num_classes = num_classes
        self.reduction = reduction
        
        # Register pos_weight as buffer (will be moved to correct device automatically)
        self.register_buffer(
            'pos_weight', 
            torch.ones(num_classes) * pos_weight
        )
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss with pos_weight for class imbalance.
        
        Args:
            inputs: Logits of shape (N, C)
            targets: Binary targets of shape (N, C)
            
        Returns:
            Focal loss value
        """
        # Sigmoid to get probabilities
        p = torch.sigmoid(inputs)
        
        # Binary cross-entropy component WITH pos_weight
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none', pos_weight=self.pos_weight
        )
        
        # Focal weight: (1 - p_t)^gamma
        # p_t = p if y=1 else (1-p)
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Alpha weighting
        alpha_weight = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # Final focal loss
        focal_loss = alpha_weight * focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# =============================================================================
# Backbone Configuration (timm-based)
# =============================================================================

# Mapping of backbone names to timm models
# Using tf_* prefix for TensorFlow/Keras-compatible weights
BACKBONE_CONFIG = {
    "tf_efficientnetv2_b0": {
        "model_name": "tf_efficientnetv2_b0",
        "feature_dim": 1280,
        "input_size": 224,
    },
    "tf_efficientnetv2_b1": {
        "model_name": "tf_efficientnetv2_b1", 
        "feature_dim": 1280,
        "input_size": 240,
    },
    "tf_efficientnetv2_b2": {
        "model_name": "tf_efficientnetv2_b2",
        "feature_dim": 1408,
        "input_size": 260,
    },
    "tf_efficientnetv2_b3": {
        "model_name": "tf_efficientnetv2_b3",
        "feature_dim": 1536,
        "input_size": 300,
    },
    # Legacy support for S/M/L variants
    "efficientnet_v2_s": {
        "model_name": "tf_efficientnetv2_s",
        "feature_dim": 1280,
        "input_size": 384,
    },
    "efficientnet_v2_m": {
        "model_name": "tf_efficientnetv2_m",
        "feature_dim": 1280,
        "input_size": 480,
    },
}


class CarboNet(pl.LightningModule):
    """
    Multi-head neural network for food recognition.
    
    Architecture (v2.0 - EfficientNetV2-B0):
        EfficientNetV2-B0 (Backbone) - via timm library
            │ 7.1M params, 224x224 input
            │
            ├── Classifier Head → Sigmoid (Multi-label ingredients)
            │   Uses Focal Loss for class imbalance
            │
            └── Regressor Head → ReLU (Nutrients: Cal, Fat, Carb, Protein)
                Uses Huber Loss for robustness
    
    Key Changes from v1.0:
        - B0 (7.1M) instead of S (21.5M) - 3x smaller, better for limited data
        - Focal Loss handles 209-class imbalance
        - SiLU activation (native to EfficientNet)
        - Proper 224x224 input matching
    
    Args:
        num_classes: Number of ingredient classes (default: 209)
        num_nutrients: Number of nutrition outputs (default: 4)
        backbone_name: timm model name (default: 'tf_efficientnetv2_b0')
            Options: 'tf_efficientnetv2_b0', 'tf_efficientnetv2_b1', etc.
        pretrained: Load ImageNet pretrained weights (default: True)
        dropout_rate: Dropout probability (default: 0.2 for B0)
        learning_rate: Initial learning rate (default: 1e-3)
        weight_decay: AdamW weight decay (default: 1e-5)
        loss_weights: Dict with 'classification' and 'regression' weights
        use_focal_loss: Use Focal Loss for classification (default: True)
        focal_gamma: Focal loss gamma parameter (default: 2.0)
        label_smoothing: Label smoothing factor (default: 0.1)
        
    Example:
        >>> model = CarboNet(num_classes=209, backbone_name='tf_efficientnetv2_b0')
        >>> trainer = pl.Trainer(max_epochs=100)
        >>> trainer.fit(model, datamodule)
    """
    
    def __init__(
        self,
        num_classes: int = 209,
        num_nutrients: int = 4,
        backbone_name: str = "tf_efficientnetv2_b0",
        pretrained: bool = True,
        dropout_rate: float = 0.3,  # Increased from 0.2 for better regularization
        learning_rate: float = 3e-4,  # Reduced from 1e-3 for stability
        weight_decay: float = 1e-4,  # Increased from 1e-5 for regularization
        loss_weights: dict[str, float] | None = None,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,  # Enabled for generalization
        pos_weight: float = 8.0,  # Reduced from 10.0 for balanced weighting
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        
        # BALANCED loss weights - reduced from 50.0 to prevent regression instability
        self.loss_weights = loss_weights or {
            "classification": 20.0,  # Prioritizes classification but allows stable regression
            "regression": 1.0        # Keep regression standard
        }
        
        self.use_focal_loss = use_focal_loss
        self.label_smoothing = label_smoothing
        self.pos_weight_value = pos_weight  # Store for BCE loss
        self.num_classes = num_classes  # Store for pos_weight tensor
        
        # =====================================================================
        # Backbone: EfficientNetV2-B0 via timm (Keras/TF architecture)
        # =====================================================================
        if backbone_name not in BACKBONE_CONFIG:
            raise ValueError(
                f"Unknown backbone: {backbone_name}. "
                f"Available: {list(BACKBONE_CONFIG.keys())}"
            )
        
        config = BACKBONE_CONFIG[backbone_name]
        
        # Create timm model without classification head
        # num_classes=0 removes the classifier, global_pool='' removes pooling
        self.backbone = timm.create_model(
            config["model_name"],
            pretrained=pretrained,
            num_classes=0,      # Remove original classifier
            global_pool='',     # We handle pooling manually
        )
        
        # Dynamic feature dimension detection
        # This handles any potential differences between model variants
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            # Handle different output formats (some models return tuples)
            if isinstance(features, (tuple, list)):
                features = features[-1]
            self.feature_dim = features.shape[1]
        
        # Adaptive pooling (handles any spatial size)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # Log model info
        num_params = sum(p.numel() for p in self.backbone.parameters())
        print(f"{'='*60}")
        print(f"CarboNet v2.0 - Architecture Summary")
        print(f"{'='*60}")
        print(f"Backbone: {config['model_name']}")
        print(f"Parameters: {num_params:,} (~{num_params/1e6:.1f}M)")
        print(f"Feature Dimension: {self.feature_dim}")
        print(f"Expected Input Size: {config['input_size']}x{config['input_size']}")
        print(f"Using Focal Loss: {use_focal_loss}")
        print(f"Label Smoothing: {label_smoothing}")
        print(f"{'='*60}")
        
        # =====================================================================
        # Head A: Multi-Label Ingredient Classifier
        # Using SiLU (Swish) activation - native to EfficientNet
        # =====================================================================
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.SiLU(inplace=True),  # Swish activation
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, num_classes)
            # No Sigmoid - using BCEWithLogitsLoss/FocalLoss for numerical stability
        )
        
        # =====================================================================
        # Head B: Nutrition Regressor
        # Simpler head since regression is more straightforward
        # Note: No final activation - targets are normalized (can be negative)
        # =====================================================================
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 256),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, num_nutrients),
            # No activation - outputs are normalized values that can be negative
        )
        
        # =====================================================================
        # Loss Functions
        # =====================================================================
        # Focal Loss for multi-label classification (handles class imbalance)
        # pos_weight handles the severe class imbalance (most labels are 0)
        if use_focal_loss:
            self.classification_loss = FocalLoss(
                alpha=0.25, 
                gamma=focal_gamma,
                pos_weight=pos_weight,
                num_classes=num_classes
            )
        else:
            # Standard BCE with pos_weight for class imbalance
            pos_weight_tensor = torch.ones(num_classes) * pos_weight
            self.register_buffer('bce_pos_weight', pos_weight_tensor)
            self.classification_loss = None  # Will use F.binary_cross_entropy_with_logits directly
        
        # Huber Loss for regression (robust to outliers in nutrition values)
        self.regression_loss = nn.HuberLoss(delta=10.0)
        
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
        features = self.backbone(x)
        
        # Handle features if they are a list/tuple (timm behavior)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        
        # Global average pooling
        pooled = self.avgpool(features)
        
        # Classification head (logits for BCEWithLogitsLoss/FocalLoss)
        logits = self.classifier(pooled)
        
        # Regression head (positive values via ReLU)
        nutrients = self.regressor(pooled)
        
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
        
        Formula: Total = w_cls * FocalLoss(logits, ingredients) + w_reg * Huber(nutrients, targets)
        
        Args:
            outputs: Model predictions
            batch: Ground truth targets
            
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Get targets
        ingredients = batch["ingredients"]
        nutrients = batch["nutrients"]
        
        # Apply label smoothing to classification targets if enabled
        if self.label_smoothing > 0:
            # Smooth towards 0.5: y_smooth = y * (1 - ε) + 0.5 * ε
            # For multi-label: smooth both 0s and 1s
            smooth_pos = 1.0 - self.label_smoothing
            smooth_neg = self.label_smoothing / 2
            ingredients = ingredients * smooth_pos + smooth_neg
        
        # Classification loss (Focal Loss or BCE)
        cls_loss = self.classification_loss(
            outputs["logits"],
            ingredients
        )
        
        # Regression loss (Huber - robust to outliers)
        reg_loss = self.regression_loss(
            outputs["nutrients"],
            nutrients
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
        
        # Log losses (batch_size for proper averaging)
        batch_size = batch["image"].size(0)
        self.log("train/loss", loss, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("train/cls_loss", loss_dict["cls_loss"], sync_dist=True, batch_size=batch_size)
        self.log("train/reg_loss", loss_dict["reg_loss"], sync_dist=True, batch_size=batch_size)
        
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
        
        # Log losses (batch_size for proper averaging)
        batch_size = batch["image"].size(0)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/cls_loss", loss_dict["cls_loss"], sync_dist=True, batch_size=batch_size)
        self.log("val/reg_loss", loss_dict["reg_loss"], sync_dist=True, batch_size=batch_size)
        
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
        
        # Log losses (batch_size for proper averaging)
        batch_size = batch["image"].size(0)
        self.log("test/loss", loss, sync_dist=True, batch_size=batch_size)
        self.log("test/cls_loss", loss_dict["cls_loss"], sync_dist=True, batch_size=batch_size)
        self.log("test/reg_loss", loss_dict["reg_loss"], sync_dist=True, batch_size=batch_size)
        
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


# =============================================================================
# Decoupled Models (v3.0) - Solves "Regression Bully" Problem
# =============================================================================

class CarboNetClassifier(pl.LightningModule):
    """
    Dedicated ingredient classification model.
    
    Decoupled from regression to prevent loss interference.
    Uses EfficientNetV2-B0 backbone with Focal Loss for class imbalance.
    
    Args:
        num_ingredients: Number of ingredient classes (default: 209)
        backbone_name: timm model name (default: 'tf_efficientnetv2_b0')
        pretrained: Load ImageNet pretrained weights (default: True)
        dropout_rate: Dropout probability (default: 0.2)
        learning_rate: Initial learning rate (default: 1e-3)
        pos_weight: Weight for positive class (handles class imbalance)
        use_focal_loss: Use Focal Loss instead of BCE (default: True)
        focal_gamma: Focal loss gamma parameter (default: 2.0)
    """
    
    def __init__(
        self,
        num_ingredients: int = 209,
        backbone_name: str = "tf_efficientnetv2_b0",
        pretrained: bool = True,
        dropout_rate: float = 0.2,
        learning_rate: float = 1e-3,
        pos_weight: float = 10.0,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        
        self.num_ingredients = num_ingredients
        self.use_focal_loss = use_focal_loss
        self.pos_weight_value = pos_weight
        
        # =====================================================================
        # Backbone: EfficientNetV2-B0 via timm
        # =====================================================================
        if backbone_name not in BACKBONE_CONFIG:
            raise ValueError(
                f"Unknown backbone: {backbone_name}. "
                f"Available: {list(BACKBONE_CONFIG.keys())}"
            )
        
        config = BACKBONE_CONFIG[backbone_name]
        
        self.backbone = timm.create_model(
            config["model_name"],
            pretrained=pretrained,
            num_classes=0,
            global_pool='',
        )
        
        # Dynamic feature dimension detection
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if isinstance(features, (tuple, list)):
                features = features[-1]
            self.feature_dim = features.shape[1]
        
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # =====================================================================
        # Classification Head
        # =====================================================================
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, num_ingredients)
        )
        
        # =====================================================================
        # Loss Function
        # =====================================================================
        if use_focal_loss:
            self.loss_fn = FocalLoss(
                alpha=0.25,
                gamma=focal_gamma,
                pos_weight=pos_weight,
                num_classes=num_ingredients
            )
        else:
            pos_weight_tensor = torch.ones(num_ingredients) * pos_weight
            self.register_buffer('bce_pos_weight', pos_weight_tensor)
            self.loss_fn = None
        
        # =====================================================================
        # Metrics
        # =====================================================================
        self.train_f1 = MultilabelF1Score(
            num_labels=num_ingredients, average="macro", threshold=0.5
        )
        self.val_f1 = MultilabelF1Score(
            num_labels=num_ingredients, average="macro", threshold=0.5
        )
        self.test_f1 = MultilabelF1Score(
            num_labels=num_ingredients, average="macro", threshold=0.5
        )
        
        self._init_weights()
        
        # Log model info
        num_params = sum(p.numel() for p in self.parameters())
        print(f"{'='*60}")
        print(f"CarboNetClassifier - Decoupled Ingredient Model")
        print(f"{'='*60}")
        print(f"Backbone: {config['model_name']}")
        print(f"Parameters: {num_params:,} (~{num_params/1e6:.1f}M)")
        print(f"Num Ingredients: {num_ingredients}")
        print(f"Pos Weight: {pos_weight}")
        print(f"Focal Loss: {use_focal_loss}")
        print(f"{'='*60}")
    
    def _init_weights(self) -> None:
        """Initialize head weights."""
        for layer in self.head:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits."""
        features = self.backbone(x)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        pooled = self.avgpool(features)
        return self.head(pooled)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return probabilities instead of logits."""
        return torch.sigmoid(self.forward(x))
    
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        images = batch['image']
        targets = batch['ingredients']
        
        logits = self(images)
        
        if self.use_focal_loss:
            loss = self.loss_fn(logits, targets)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=self.bce_pos_weight
            )
        
        # Update metrics
        probs = torch.sigmoid(logits)
        self.train_f1.update(probs, targets.int())
        
        batch_size = images.size(0)
        self.log('train/loss', loss, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_train_epoch_end(self) -> None:
        self.log('train/f1_macro', self.train_f1.compute(), prog_bar=True)
        self.train_f1.reset()
    
    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        images = batch['image']
        targets = batch['ingredients']
        
        logits = self(images)
        
        if self.use_focal_loss:
            loss = self.loss_fn(logits, targets)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=self.bce_pos_weight
            )
        
        probs = torch.sigmoid(logits)
        self.val_f1.update(probs, targets.int())
        
        batch_size = images.size(0)
        self.log('val/loss', loss, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_validation_epoch_end(self) -> None:
        self.log('val/f1_macro', self.val_f1.compute(), prog_bar=True)
        self.val_f1.reset()
    
    def test_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        images = batch['image']
        targets = batch['ingredients']
        
        logits = self(images)
        
        if self.use_focal_loss:
            loss = self.loss_fn(logits, targets)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=self.bce_pos_weight
            )
        
        probs = torch.sigmoid(logits)
        self.test_f1.update(probs, targets.int())
        
        batch_size = images.size(0)
        self.log('test/loss', loss, batch_size=batch_size)
        
        return loss
    
    def on_test_epoch_end(self) -> None:
        self.log('test/f1_macro', self.test_f1.compute())
        self.test_f1.reset()
    
    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=1e-4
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
            }
        }


class CarboNetRegressor(pl.LightningModule):
    """
    Dedicated nutrition regression model.
    
    Decoupled from classification to prevent loss interference.
    Uses EfficientNetV2-B0 backbone with Huber Loss for robustness.
    
    v4.1 Changes:
        - Configurable Huber delta (default 1.5, was 10.0)
        - Smaller delta = more robust to calorie outliers
    
    Args:
        num_nutrients: Number of nutrition outputs (default: 4 - Cal, Fat, Carb, Protein)
        backbone_name: timm model name (default: 'tf_efficientnetv2_b0')
        pretrained: Load ImageNet pretrained weights (default: True)
        dropout_rate: Dropout probability (default: 0.2)
        learning_rate: Initial learning rate (default: 1e-3)
        huber_delta: Huber loss delta parameter (default: 1.5)
    """
    
    def __init__(
        self,
        num_nutrients: int = 4,
        backbone_name: str = "tf_efficientnetv2_b0",
        pretrained: bool = True,
        dropout_rate: float = 0.2,
        learning_rate: float = 1e-3,
        huber_delta: float = 1.5,  # v4.1: Configurable, reduced from 10.0
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        
        self.num_nutrients = num_nutrients
        self.huber_delta = huber_delta
        
        # =====================================================================
        # Backbone: EfficientNetV2-B0 via timm
        # =====================================================================
        if backbone_name not in BACKBONE_CONFIG:
            raise ValueError(
                f"Unknown backbone: {backbone_name}. "
                f"Available: {list(BACKBONE_CONFIG.keys())}"
            )
        
        config = BACKBONE_CONFIG[backbone_name]
        
        self.backbone = timm.create_model(
            config["model_name"],
            pretrained=pretrained,
            num_classes=0,
            global_pool='',
        )
        
        # Dynamic feature dimension detection
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if isinstance(features, (tuple, list)):
                features = features[-1]
            self.feature_dim = features.shape[1]
        
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # =====================================================================
        # Regression Head
        # =====================================================================
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 256),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, num_nutrients),
            # No activation - outputs are normalized values
        )
        
        # =====================================================================
        # Loss Function
        # =====================================================================
        # Huber Loss with configurable delta for robustness to calorie outliers
        # Smaller delta = more like MAE for large errors (robust)
        # Larger delta = more like MSE for small errors (smooth)
        self.loss_fn = nn.HuberLoss(delta=self.huber_delta)
        
        # =====================================================================
        # Metrics
        # =====================================================================
        self.train_mae = MeanAbsoluteError()
        self.val_mae = MeanAbsoluteError()
        self.test_mae = MeanAbsoluteError()
        
        self._init_weights()
        
        # Log model info
        num_params = sum(p.numel() for p in self.parameters())
        print(f"{'='*60}")
        print(f"CarboNetRegressor - Decoupled Nutrition Model")
        print(f"{'='*60}")
        print(f"Backbone: {config['model_name']}")
        print(f"Parameters: {num_params:,} (~{num_params/1e6:.1f}M)")
        print(f"Num Nutrients: {num_nutrients}")
        print(f"{'='*60}")
    
    def _init_weights(self) -> None:
        """Initialize head weights."""
        for layer in self.head:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning nutrient predictions."""
        features = self.backbone(x)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        pooled = self.avgpool(features)
        return self.head(pooled)
    
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        images = batch['image']
        targets = batch['nutrients']
        
        preds = self(images)
        loss = self.loss_fn(preds, targets)
        
        self.train_mae.update(preds, targets)
        
        batch_size = images.size(0)
        self.log('train/loss', loss, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_train_epoch_end(self) -> None:
        self.log('train/mae', self.train_mae.compute(), prog_bar=True)
        self.train_mae.reset()
    
    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        images = batch['image']
        targets = batch['nutrients']
        
        preds = self(images)
        loss = self.loss_fn(preds, targets)
        
        self.val_mae.update(preds, targets)
        
        # Un-normalize for readable logs (assuming calories normalized by 2000)
        # Normalization factors from dataset: cal/2000, fat/100, carb/300, protein/150
        pred_cal = preds[:, 0] * 2000.0
        true_cal = targets[:, 0] * 2000.0
        cal_error = torch.abs(pred_cal - true_cal).mean()
        
        batch_size = images.size(0)
        self.log('val/loss', loss, prog_bar=True, batch_size=batch_size)
        self.log('val/mae_calories', cal_error, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_validation_epoch_end(self) -> None:
        self.log('val/mae', self.val_mae.compute(), prog_bar=True)
        self.val_mae.reset()
    
    def test_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        images = batch['image']
        targets = batch['nutrients']
        
        preds = self(images)
        loss = self.loss_fn(preds, targets)
        
        self.test_mae.update(preds, targets)
        
        batch_size = images.size(0)
        self.log('test/loss', loss, batch_size=batch_size)
        
        return loss
    
    def on_test_epoch_end(self) -> None:
        self.log('test/mae', self.test_mae.compute())
        self.test_mae.reset()
    
    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=1e-4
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
            }
        }
