"""
CarboTrackr FastAPI Inference Server v2.0
=========================================
Production API for food recognition using the trained CarboNet models.

Supports:
    - Decoupled models (v3.0): Separate classifier and regressor
    - Auto-discovery of latest trained models from runs/ directory
    - Proper nutrition denormalization

Endpoints:
    POST /predict/image - Predict ingredients and nutrition from food image

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Reference:
    Model: EfficientNetV2-B0 backbone networks
"""

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import torch
import yaml
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from src.model import CarboNet, CarboNetClassifier, CarboNetRegressor


# =============================================================================
# Configuration
# =============================================================================

CONFIG_PATH = Path("configs/config.yaml")
RUNS_DIR = Path("runs")
DEFAULT_MODEL_PATH = Path("checkpoints/carbonet-best.ckpt")
DEFAULT_CLASSIFIER_PATH = Path("checkpoints/carbonet-classifier-best.ckpt")
DEFAULT_REGRESSOR_PATH = Path("checkpoints/carbonet-regressor-best.ckpt")
DEFAULT_LABELS_PATH = Path("processed_dataset/ingredient_labels.json")


def load_config() -> dict[str, Any]:
    """Load configuration from YAML file."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    return {}


def find_latest_checkpoint(mode: str) -> Path | None:
    """
    Find the latest checkpoint for a given mode from runs/ directory.
    
    Searches for the most recent run directory containing the specified mode
    and returns the path to the best checkpoint.
    
    Args:
        mode: Either 'classification' or 'regression'
        
    Returns:
        Path to the best checkpoint, or None if not found
    """
    if not RUNS_DIR.exists():
        return None
    
    # Find all run directories matching the mode
    run_dirs = sorted(
        [d for d in RUNS_DIR.iterdir() if d.is_dir() and mode in d.name],
        reverse=True  # Most recent first (timestamp-sorted)
    )
    
    for run_dir in run_dirs:
        checkpoint_dir = run_dir / "checkpoints"
        if checkpoint_dir.exists():
            # Look for the best checkpoint
            best_checkpoint = checkpoint_dir / f"carbonet-{mode.split('_')[0][:10]}-best.ckpt"
            if best_checkpoint.exists():
                return best_checkpoint
            
            # Alternative naming patterns
            patterns = [
                f"carbonet-{mode[:10]}*-best.ckpt",
                "carbonet-classifier-best.ckpt" if "class" in mode else "carbonet-regressor-best.ckpt",
            ]
            for pattern in patterns:
                matches = list(checkpoint_dir.glob(pattern))
                if matches:
                    return matches[0]
    
    return None


# =============================================================================
# Response Models
# =============================================================================

class NutritionInfo(BaseModel):
    """Nutritional information response model."""
    calories: float = Field(..., description="Estimated calories (kcal)")
    fat: float = Field(..., description="Estimated fat (g)")
    carb: float = Field(..., description="Estimated carbohydrates (g)")
    protein: float = Field(..., description="Estimated protein (g)")


class PredictionResponse(BaseModel):
    """Full prediction response model."""
    dish: list[str] = Field(..., description="Detected ingredients")
    nutrition: NutritionInfo = Field(..., description="Estimated nutrition values")
    confidence_scores: dict[str, float] | None = Field(
        None, description="Confidence scores for top ingredients"
    )


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    model_loaded: bool
    device: str


# =============================================================================
# Model & Preprocessing State
# =============================================================================

class ModelState:
    """
    Singleton state container for model and preprocessing.
    
    Supports two modes:
        1. Decoupled: Separate classifier and regressor models
        2. Combined: Single multi-task model (legacy)
    
    Loaded once at startup via lifespan events.
    """
    # Decoupled models (v3.0)
    classifier: CarboNetClassifier | None = None
    regressor: CarboNetRegressor | None = None
    
    # Combined model (legacy)
    model: CarboNet | None = None
    
    # Shared state
    device: torch.device | None = None
    transform: A.Compose | None = None
    ingredient_names: dict[int, str] | None = None
    config: dict[str, Any] = {}
    use_decoupled: bool = False  # True if using separate models
    
    # Nutrition denormalization stats (from training data)
    # Must match the values used during training
    nutrition_stats: dict[str, np.ndarray] | None = None
    
    @classmethod
    def is_ready(cls) -> bool:
        """Check if models are loaded and ready for inference."""
        if cls.use_decoupled:
            return (
                cls.classifier is not None and 
                cls.regressor is not None and 
                cls.transform is not None
            )
        return cls.model is not None and cls.transform is not None
    
    @classmethod
    def denormalize_nutrition(cls, normalized: np.ndarray) -> np.ndarray:
        """
        Convert normalized nutrition values back to original scale.
        
        Args:
            normalized: Normalized values [cal, fat, carb, protein]
            
        Returns:
            Denormalized values in original units (kcal, g, g, g)
        """
        if cls.nutrition_stats is None:
            # Fallback to default stats if not loaded
            # These should match Nutrition5kDataset.DEFAULT_NUTRITION_STATS
            mean = np.array([250.0, 15.0, 25.0, 15.0], dtype=np.float32)
            std = np.array([200.0, 15.0, 20.0, 12.0], dtype=np.float32)
        else:
            mean = cls.nutrition_stats["mean"]
            std = cls.nutrition_stats["std"]
        
        return normalized * std + mean


def get_inference_transform(image_size: int = 224) -> A.Compose:
    """
    Create inference transform pipeline.
    
    Same as validation transforms - no augmentation.
    
    Args:
        image_size: Target image dimension
        
    Returns:
        Albumentations Compose pipeline
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def load_model(
    checkpoint_path: Path,
    device: torch.device
) -> CarboNet:
    """
    Load trained CarboNet model from checkpoint.
    
    Args:
        checkpoint_path: Path to .ckpt file
        device: Target device (CPU/CUDA)
        
    Returns:
        Loaded CarboNet model in eval mode
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}\n"
            "Train the model first: python train.py"
        )
    
    # Load from Lightning checkpoint
    # Using strict=False to handle architecture changes gracefully
    model = CarboNet.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        strict=False
    )
    model.eval()
    model.to(device)
    
    return model


def load_classifier(
    checkpoint_path: Path,
    device: torch.device
) -> CarboNetClassifier:
    """
    Load trained CarboNetClassifier from checkpoint.
    
    Args:
        checkpoint_path: Path to classifier .ckpt file
        device: Target device (CPU/CUDA)
        
    Returns:
        Loaded CarboNetClassifier in eval mode
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {checkpoint_path}\n"
            "Train the classifier first: python train.py --mode classification"
        )
    
    model = CarboNetClassifier.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        strict=False
    )
    model.eval()
    model.to(device)
    
    return model


def load_regressor(
    checkpoint_path: Path,
    device: torch.device
) -> CarboNetRegressor:
    """
    Load trained CarboNetRegressor from checkpoint.
    
    Args:
        checkpoint_path: Path to regressor .ckpt file
        device: Target device (CPU/CUDA)
        
    Returns:
        Loaded CarboNetRegressor in eval mode
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Regressor checkpoint not found: {checkpoint_path}\n"
            "Train the regressor first: python train.py --mode regression"
        )
    
    model = CarboNetRegressor.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        strict=False
    )
    model.eval()
    model.to(device)
    
    return model


def load_nutrition_stats(run_dir: Path) -> dict[str, np.ndarray] | None:
    """
    Load nutrition normalization stats from a run's resolved config.
    
    Falls back to default stats if not available.
    
    Args:
        run_dir: Path to the run directory containing config_resolved.yaml
        
    Returns:
        Dictionary with 'mean' and 'std' arrays, or None
    """
    # Try to load from the run's saved metadata
    config_path = run_dir / "config_resolved.yaml"
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        
        # Check if nutrition stats were saved
        stats = config.get("nutrition_stats")
        if stats:
            return {
                "mean": np.array(stats["mean"], dtype=np.float32),
                "std": np.array(stats["std"], dtype=np.float32),
            }
    
    # Return default stats matching Nutrition5kDataset.DEFAULT_NUTRITION_STATS
    return {
        "mean": np.array([250.0, 15.0, 25.0, 15.0], dtype=np.float32),
        "std": np.array([200.0, 15.0, 20.0, 12.0], dtype=np.float32),
    }


def load_ingredient_labels(labels_path: Path) -> dict[int, str]:
    """
    Load ingredient index-to-name mapping.
    
    Args:
        labels_path: Path to ingredient_labels.json
        
    Returns:
        Dictionary mapping index to ingredient name
    """
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}\n"
            "Run preprocessing first: python main.py"
        )
    
    with open(labels_path, "r") as f:
        data = json.load(f)
    
    # Create reverse mapping (index -> name)
    vocab = data.get("vocabulary", {})
    return {v: k for k, v in vocab.items()}


# =============================================================================
# Lifespan Events (Startup/Shutdown)
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    
    Loads model(s) and preprocessing pipeline on startup.
    Cleans up resources on shutdown.
    
    Model Loading Priority:
        1. Auto-discover from runs/ directory (latest training runs)
        2. Check explicit paths in config
        3. Check default checkpoint paths
        4. Fall back to combined model if decoupled not available
    """
    # =========================================================================
    # Startup: Load Model(s)
    # =========================================================================
    print("=" * 60)
    print("CarboTrackr API v2.0 - Starting up...")
    print("=" * 60)
    
    # Load configuration
    ModelState.config = load_config()
    
    # Determine device
    ModelState.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {ModelState.device}")
    
    # Get paths from config
    inference_config = ModelState.config.get("inference", {})
    
    # =========================================================================
    # Auto-discover checkpoints from runs/ directory
    # =========================================================================
    classifier_path = None
    regressor_path = None
    classifier_run_dir = None
    regressor_run_dir = None
    
    # 1. Try auto-discovery from runs/
    print("\n🔍 Searching for trained models...")
    
    auto_classifier = find_latest_checkpoint("classification")
    if auto_classifier:
        classifier_path = auto_classifier
        classifier_run_dir = auto_classifier.parent.parent
        print(f"  ✓ Found classifier: {classifier_path}")
    
    auto_regressor = find_latest_checkpoint("regression")
    if auto_regressor:
        regressor_path = auto_regressor
        regressor_run_dir = auto_regressor.parent.parent
        print(f"  ✓ Found regressor: {regressor_path}")
    
    # 2. Override with explicit config paths if specified
    if inference_config.get("classifier_checkpoint"):
        explicit_path = Path(inference_config["classifier_checkpoint"])
        if explicit_path.exists():
            classifier_path = explicit_path
            print(f"  → Using config classifier: {classifier_path}")
    
    if inference_config.get("regressor_checkpoint"):
        explicit_path = Path(inference_config["regressor_checkpoint"])
        if explicit_path.exists():
            regressor_path = explicit_path
            print(f"  → Using config regressor: {regressor_path}")
    
    # 3. Fall back to default paths
    if classifier_path is None and DEFAULT_CLASSIFIER_PATH.exists():
        classifier_path = DEFAULT_CLASSIFIER_PATH
        print(f"  → Using default classifier: {classifier_path}")
    
    if regressor_path is None and DEFAULT_REGRESSOR_PATH.exists():
        regressor_path = DEFAULT_REGRESSOR_PATH
        print(f"  → Using default regressor: {regressor_path}")
    
    # Combined model path (legacy)
    combined_model_path = Path(
        inference_config.get("model_checkpoint", DEFAULT_MODEL_PATH)
    )
    
    labels_path = Path(
        ModelState.config.get("data", {}).get("labels_file", DEFAULT_LABELS_PATH)
    )
    if not labels_path.is_absolute():
        data_root = ModelState.config.get("data", {}).get("root_dir", "./processed_dataset")
        labels_path = Path(data_root) / "ingredient_labels.json"
    
    # Get image size from config
    image_size = ModelState.config.get("data", {}).get("image_size", 224)
    
    try:
        # Priority: Try loading decoupled models first
        if classifier_path and regressor_path and classifier_path.exists() and regressor_path.exists():
            print("\n📊 Loading DECOUPLED models (v3.0)...")
            print(f"  - Classifier: {classifier_path}")
            ModelState.classifier = load_classifier(classifier_path, ModelState.device)
            print(f"    ✓ Loaded ({ModelState.classifier.num_ingredients} ingredients)")
            
            print(f"  - Regressor: {regressor_path}")
            ModelState.regressor = load_regressor(regressor_path, ModelState.device)
            print(f"    ✓ Loaded ({ModelState.regressor.num_nutrients} nutrients)")
            
            # Load nutrition stats for denormalization
            if regressor_run_dir:
                ModelState.nutrition_stats = load_nutrition_stats(regressor_run_dir)
                print(f"    ✓ Nutrition stats loaded from {regressor_run_dir.name}")
            else:
                ModelState.nutrition_stats = load_nutrition_stats(Path("."))
                print("    ⚠ Using default nutrition stats")
            
            ModelState.use_decoupled = True
            print("\n✓ Using DECOUPLED inference (classifier + regressor)")
            
        elif combined_model_path.exists():
            print("\n📊 Loading COMBINED model (legacy)...")
            print(f"  - Model: {combined_model_path}")
            ModelState.model = load_model(combined_model_path, ModelState.device)
            print(f"    ✓ Loaded ({ModelState.model.hparams.backbone_name})")
            
            ModelState.nutrition_stats = load_nutrition_stats(Path("."))
            ModelState.use_decoupled = False
            print("\n✓ Using COMBINED inference (multi-task)")
            
        else:
            raise FileNotFoundError(
                "No trained models found!\n"
                "Train decoupled models:\n"
                "  python train.py --mode classification\n"
                "  python train.py --mode regression\n"
                "Or train combined model:\n"
                "  python train.py --mode combined"
            )
        
        # Load ingredient labels
        print(f"\nLoading labels from: {labels_path}")
        ModelState.ingredient_names = load_ingredient_labels(labels_path)
        print(f"Loaded {len(ModelState.ingredient_names)} ingredient labels")
        
        # Create transform
        ModelState.transform = get_inference_transform(image_size)
        print(f"Transform ready (image_size={image_size})")
        
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("API will start but predictions will fail until models are available.")
    except Exception as e:
        print(f"ERROR loading model: {e}")
        raise
    
    print("=" * 60)
    print("CarboTrackr API - Ready!")
    print("=" * 60)
    
    yield
    
    # =========================================================================
    # Shutdown: Cleanup
    # =========================================================================
    print("CarboTrackr API - Shutting down...")
    ModelState.model = None
    ModelState.classifier = None
    ModelState.regressor = None
    ModelState.transform = None
    ModelState.ingredient_names = None
    
    # Clear CUDA cache if using GPU
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="CarboTrackr API",
    description="Food recognition API for ingredient detection and nutrition estimation",
    version="0.1.0",
    lifespan=lifespan
)

# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/", tags=["Info"])
async def root() -> dict[str, str]:
    """Root endpoint with API info."""
    return {
        "service": "CarboTrackr API",
        "version": "0.1.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
async def health_check() -> HealthResponse:
    """Health check endpoint for monitoring."""
    return HealthResponse(
        status="healthy" if ModelState.is_ready() else "degraded",
        model_loaded=ModelState.is_ready(),
        device=str(ModelState.device) if ModelState.device else "unknown"
    )


class InferenceMode(BaseModel):
    """Inference mode information."""
    mode: str
    classifier_loaded: bool
    regressor_loaded: bool
    combined_loaded: bool


@app.get("/inference-mode", response_model=InferenceMode, tags=["Info"])
async def get_inference_mode() -> InferenceMode:
    """Get current inference mode and model status."""
    return InferenceMode(
        mode="decoupled" if ModelState.use_decoupled else "combined",
        classifier_loaded=ModelState.classifier is not None,
        regressor_loaded=ModelState.regressor is not None,
        combined_loaded=ModelState.model is not None
    )


@app.post("/predict/image", response_model=PredictionResponse, tags=["Prediction"])
async def predict_image(
    file: UploadFile = File(..., description="Food image (JPEG/PNG)")
) -> PredictionResponse:
    """
    Predict ingredients and nutrition from a food image.
    
    Accepts JPEG or PNG images. Returns detected ingredients and
    estimated nutritional values (calories, fat, carbs, protein).
    
    Args:
        file: Uploaded image file
        
    Returns:
        PredictionResponse with ingredients and nutrition
        
    Raises:
        HTTPException: If model not loaded or image processing fails
    """
    # =========================================================================
    # Validate State
    # =========================================================================
    if not ModelState.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first: python train.py"
        )
    
    # =========================================================================
    # Validate File
    # =========================================================================
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Expected image/jpeg or image/png"
        )
    
    # =========================================================================
    # Load and Preprocess Image
    # =========================================================================
    try:
        # Read image bytes
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_array = np.array(image)
        
        # Apply transforms
        transformed = ModelState.transform(image=image_array)
        input_tensor = transformed["image"].unsqueeze(0)  # Add batch dimension
        input_tensor = input_tensor.to(ModelState.device)
        
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to process image: {str(e)}"
        )
    
    # =========================================================================
    # Run Inference
    # =========================================================================
    try:
        with torch.no_grad():
            if ModelState.use_decoupled:
                # Decoupled inference: Run both models separately
                # ~30ms total on RTX GPU (15ms each)
                
                # Classification (Ingredients)
                class_logits = ModelState.classifier(input_tensor)
                probabilities = torch.sigmoid(class_logits).squeeze(0).cpu().numpy()
                
                # Regression (Nutrition)
                nutrients = ModelState.regressor(input_tensor).squeeze(0).cpu().numpy()
                
            else:
                # Combined inference: Single forward pass (legacy)
                outputs = ModelState.model.predict_proba(input_tensor)
                probabilities = outputs["probabilities"].squeeze(0).cpu().numpy()
                nutrients = outputs["nutrients"].squeeze(0).cpu().numpy()
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )
    
    # =========================================================================
    # Post-process Results
    # =========================================================================
    # Get classification threshold from config
    threshold = ModelState.config.get("inference", {}).get(
        "classification_threshold", 0.5
    )
    
    # Threshold predictions to get detected ingredients
    detected_indices = np.where(probabilities > threshold)[0]
    detected_ingredients = [
        ModelState.ingredient_names.get(idx, f"ingredient_{idx}")
        for idx in detected_indices
    ]
    
    # Get confidence scores for detected ingredients
    confidence_scores = {
        ModelState.ingredient_names.get(idx, f"ingredient_{idx}"): float(probabilities[idx])
        for idx in detected_indices
    }
    
    # Sort by confidence
    confidence_scores = dict(
        sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True)
    )
    
    # Denormalize nutrition values back to original scale
    # Model outputs normalized values, we need kcal and grams
    denorm_nutrients = ModelState.denormalize_nutrition(nutrients)
    
    # Ensure non-negative values (nutrition can't be negative)
    denorm_nutrients = np.maximum(denorm_nutrients, 0)
    
    # Build response
    return PredictionResponse(
        dish=sorted(detected_ingredients),  # Alphabetically sorted
        nutrition=NutritionInfo(
            calories=round(float(denorm_nutrients[0]), 1),
            fat=round(float(denorm_nutrients[1]), 2),
            carb=round(float(denorm_nutrients[2]), 2),
            protein=round(float(denorm_nutrients[3]), 2)
        ),
        confidence_scores=confidence_scores
    )


@app.get("/ingredients", tags=["Info"])
async def list_ingredients() -> dict[str, Any]:
    """
    List all supported ingredient classes.
    
    Returns:
        Dictionary with ingredient count and list
    """
    if ModelState.ingredient_names is None:
        raise HTTPException(
            status_code=503,
            detail="Ingredient labels not loaded"
        )
    
    ingredients = list(ModelState.ingredient_names.values())
    return {
        "count": len(ingredients),
        "ingredients": sorted(ingredients)
    }


@app.get("/model-info", tags=["Info"])
async def get_model_info() -> dict[str, Any]:
    """
    Get detailed information about loaded models.
    
    Returns:
        Dictionary with model architecture and configuration details
    """
    info = {
        "inference_mode": "decoupled" if ModelState.use_decoupled else "combined",
        "device": str(ModelState.device),
        "ready": ModelState.is_ready(),
    }
    
    if ModelState.use_decoupled:
        if ModelState.classifier:
            info["classifier"] = {
                "num_ingredients": ModelState.classifier.num_ingredients,
                "backbone": ModelState.classifier.hparams.get("backbone_name", "unknown"),
                "dropout_rate": ModelState.classifier.hparams.get("dropout_rate", "unknown"),
            }
        if ModelState.regressor:
            info["regressor"] = {
                "num_nutrients": ModelState.regressor.num_nutrients,
                "backbone": ModelState.regressor.hparams.get("backbone_name", "unknown"),
                "huber_delta": ModelState.regressor.hparams.get("huber_delta", "unknown"),
            }
    else:
        if ModelState.model:
            info["model"] = {
                "backbone": ModelState.model.hparams.get("backbone_name", "unknown"),
                "num_classes": ModelState.model.hparams.get("num_classes", "unknown"),
                "num_nutrients": ModelState.model.hparams.get("num_nutrients", "unknown"),
            }
    
    if ModelState.nutrition_stats:
        info["nutrition_normalization"] = {
            "mean": ModelState.nutrition_stats["mean"].tolist(),
            "std": ModelState.nutrition_stats["std"].tolist(),
            "labels": ["calories (kcal)", "fat (g)", "carb (g)", "protein (g)"],
        }
    
    return info


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
