# CarboTrackr: Deep Learning for Food Recognition and Nutritional Estimation
## Thesis Analysis & Production Readiness Assessment

**Analysis Date:** February 5, 2026  
**Author:** Alex Su  
**Status:** Critical Evaluation for Thesis & Production Deployment

---

## Table of Contents

1. [Glossary of Terms](#glossary-of-terms)
2. [Abstract](#abstract)
3. [Methodology](#1-methodology)
   - [1.1 Model Architecture](#11-model-architecture)
   - [1.2 Training Configuration](#12-training-configuration)
   - [1.3 Data Augmentation Pipeline](#13-data-augmentation-pipeline)
4. [Dataset Analysis](#2-dataset-analysis)
   - [2.1 Data Source: Nutrition5k](#21-data-source-nutrition5k-full-dataset-context)
   - [2.2 CarboTrackr Subset](#22-carbotrackr-subset-what-i-used)
   - [2.3 Effective Dataset Size](#23-effective-dataset-size)
   - [2.4 Class Imbalance Analysis](#24-class-imbalance-analysis)
   - [2.5 Nutritional Value Distribution](#25-nutritional-value-distribution)
5. [Training Results Analysis](#3-training-results-analysis)
   - [3.1 Classifier Performance](#31-classifier-performance)
   - [3.2 Regressor Performance](#32-regressor-performance)
6. [Critical Gaps & Limitations](#4-critical-gaps--limitations)
   - [4.1 Dataset Limitations](#41-dataset-limitations-critical)
   - [4.2 My Model's Limitations](#42-my-models-limitations)
   - [4.3 Evaluation Gaps](#43-evaluation-gaps-i-need-to-address)
7. [Production Readiness Assessment](#5-production-readiness-assessment)
   - [5.1 For React App Integration](#51-for-react-app-integration)
   - [5.2 My Recommended Production Strategy](#52-my-recommended-production-strategy)
   - [5.3 User-Facing Recommendations](#53-user-facing-recommendations)
8. [Conclusions](#6-conclusions)
   - [6.1 For Thesis](#61-for-thesis)
   - [6.2 For Production App](#62-for-production-app)
9. [My Recommendations for Future Work](#7-my-recommendations-for-future-work)
   - [7.1 Short-Term](#71-short-term-before-production)
   - [7.2 Medium-Term](#72-medium-term-model-improvement)
   - [7.3 Long-Term](#73-long-term-research-directions)
10. [Appendix: Key Metrics Summary](#appendix-key-metrics-summary)

---

## Glossary of Terms

| Term | Definition |
|------|------------|
| **F1-Score** | A measure of model accuracy that balances precision (how many predictions were correct) and recall (how many actual items were found). Ranges from 0 to 1, where 1 is perfect. |
| **F1-Macro** | F1-Score averaged equally across all classes, regardless of how common each class is. Gives equal weight to rare and common ingredients. |
| **MAE (Mean Absolute Error)** | Average difference between predicted and actual values. E.g., MAE of 65 kCal means predictions are off by 65 calories on average. |
| **Multi-label Classification** | A task where each image can have multiple correct labels (e.g., a dish containing chicken, rice, AND vegetables simultaneously). |
| **Backbone** | The main feature-extraction network (like EfficientNetV2) that "sees" the image and extracts meaningful patterns. |
| **Head** | The final layers of a neural network that make the actual prediction (classification or regression) based on backbone features. |
| **Transfer Learning** | Using a model pre-trained on millions of images (ImageNet) and fine-tuning it for food recognition, rather than training from scratch. |
| **EfficientNetV2-B0** | A compact, efficient neural network architecture optimized for image recognition. "B0" is the smallest variant with 7.1 million parameters. |
| **Focal Loss** | A loss function designed to handle imbalanced data by focusing training on hard-to-classify examples rather than easy ones. |
| **Huber Loss** | A loss function for regression that is less sensitive to outliers (extreme values) than standard squared error. |
| **Epoch** | One complete pass through the entire training dataset. Training for 150 epochs means the model saw all images 150 times. |
| **Validation Set** | A held-out portion of data (15%) used to evaluate model performance during training, without the model learning from it. |
| **Test Set** | A completely separate portion of data (10%) used only for final evaluation after training is complete. |
| **Overfitting** | When a model memorizes training data instead of learning general patterns, causing poor performance on new images. |
| **Class Imbalance** | When some categories have many examples (olive oil: 1,653) while others have very few (<10), making rare classes hard to learn. |
| **Long-tail Distribution** | A data distribution where a few categories are very common, but most categories are rare (like a long tail on a graph). |
| **Inference** | Using a trained model to make predictions on new images (as opposed to training the model). |
| **Confidence Score** | A probability (0-100%) indicating how certain the model is about its prediction. Higher = more confident. |
| **MixUp** | A data augmentation technique that creates new training examples by blending two images together, helping prevent overfitting. |
| **USDA/FDC Database** | The U.S. Department of Agriculture's FoodData Central — a comprehensive database of nutritional information for foods. |
| **Uncertainty Quantification** | Methods to estimate how confident or uncertain a model is about its predictions. |

---

## Abstract

This is a decoupled deep learning model lifecycle I developed for automatic food recognition and nutritional estimation from images. The system employs a dual-model architecture: (1) a multi-label **Classifier** for ingredient detection across 209 food categories, and (2) a **Regressor** for predicting nutritional values (calories, protein, fat, carbohydrates). I built the models on an EfficientNetV2-B0 backbone with transfer learning and trained them on a subset of the Nutrition5k dataset comprising **2,628 validated food images**.

**Key Results:**
- **Classifier:** Best Validation F1-Score (Macro) of **~0.58-0.62** (209-class multi-label)
- **Regressor:** Best Validation MAE of **~55-70 kCal** for calorie prediction

While these results demonstrate proof-of-concept viability, significant limitations exist that impact real-world production deployment. In this analysis, I provide an honest assessment of my model's capabilities, the dataset constraints I faced, and my recommendations for future improvement.

---

## 1. Methodology

### 1.1 Model Architecture

#### Decoupled Design Philosophy
I designed my system with a **decoupled architecture** to solve the regression problem, where regression loss dominates training in multi-task learning scenarios.

| Component | Architecture | Parameters | Purpose |
|-----------|--------------|------------|---------|
| **Backbone** | EfficientNetV2-B0 (timm) | 7.1M | Feature extraction |
| **Classifier Head** | FC layers + Sigmoid | ~260K | 209-class multi-label classification |
| **Regressor Head** | FC layers | ~5K | 4-value regression (cal, protein, fat, carb) |

#### Loss Functions
- **Classifier:** Focal Loss (γ=2.5, α=0.25, pos_weight=10.0) — Addresses severe class imbalance
- **Regressor:** Huber Loss (δ=1.5) — Robust to nutritional value outliers

### 1.2 Training Configuration

| Parameter | Classifier | Regressor |
|-----------|------------|-----------|
| Optimizer | AdamW (weight decay=1e-2) | AdamW (weight decay=1e-2) |
| Learning Rate | 3e-4 (head), 3e-5 (backbone) | 3e-4 (head), 3e-5 (backbone) |
| Scheduler | CosineAnnealingWarmRestarts | CosineAnnealingWarmRestarts |
| Batch Size | 32 | 32 |
| Max Epochs | 150 | 150 |
| Early Stopping | Patience=30 | Patience=50 |
| Precision | 16-bit mixed | 16-bit mixed |

### 1.3 Data Augmentation Pipeline

I implemented augmentation via Albumentations:
- Horizontal/Vertical Flip
- Rotation (±30°)
- Color Jitter (brightness, contrast, saturation)
- CoarseDropout (CutOut-style)
- **MixUp** (α=0.2) — Critical for small dataset regularization

---

## 2. Dataset Analysis

### 2.1 Data Source: Nutrition5k (Full Dataset Context)

The original [Nutrition5k dataset](https://github.com/google-research-datasets/Nutrition5k) (Thames et al., 2021) is a comprehensive food recognition dataset released by Google Research.

#### Full Dataset Specifications

| Component | Count | Notes |
|-----------|-------|-------|
| **Unique Dishes** | 5,006 | Each dish has verified nutritional labels |
| **Overhead RGB Images** | ~5,006 | One high-quality image per dish |
| **Overhead Depth Images** | ~5,006 | RGB-D capture (I did not use this) |
| **Side-Angle Videos** | ~20,000 | 4 rotating camera videos per dish (Cameras A-D) |
| **Raw Dataset Size** | 181 GB | Includes all videos and depth data |

#### Potential Image Extraction from Videos

Researchers can extract frames from the 4 side-angle videos to significantly expand the dataset:

| Extraction Strategy | Images per Dish | Total Images | Use Case |
|---------------------|-----------------|--------------|----------|
| **Raw frames (all)** | 1,200 - 1,800 | ~1.5 Million | Not recommended (redundancy) |
| **Every 5th frame** | 240 - 360 | ~300,000 - 400,000 | Standard research practice |
| **Every 20th frame** | 60 - 80 | ~300,000 - 400,000 | Optimal for single-GPU training |
| **Overhead only** | 1 | ~5,000 | Minimal approach |

> **Why I Didn't Extract Video Frames:**
> - Adjacent video frames are nearly identical (temporal redundancy)
> - Risk of overfitting to specific lighting/angle rather than food content
> - Compute constraints: Training on 1M+ images requires multi-GPU setup
> - For my thesis scope: Overhead images provide cleaner, standardized viewpoint

### 2.2 CarboTrackr Subset (What I Used)

| Metric | Value |
|--------|-------|
| **Original Dishes in Nutrition5k** | 5,006 |
| **Dishes with Complete Metadata** | 4,768 |
| **Final Valid Samples (after filtering)** | 2,628 |
| **Data Loss** | **44.9%** (due to missing images/alignment) |
| **Unique Ingredients** | 209 (reduced to 194 in final set) |
| **Images per Dish Used** | 1 (overhead RGB only) |
| **Train/Val/Test Split** | 75% / 15% / 10% |

#### Why Only 2,628 Samples?

| Exclusion Reason | Count Lost |
|------------------|------------|
| Missing overhead RGB image | 1,524 |
| Missing side-angle images | 614 |
| Missing overhead depth | 2 |
| **Total Excluded** | **2,140** |

### 2.3 Effective Dataset Size

| Split | Samples | Reality Check |
|-------|---------|---------------|
| Training | ~1,971 | **Critically small for 209-class problem** |
| Validation | ~394 | ~2 samples per class on average |
| Test | ~263 | Statistically unreliable per-class evaluation |

### 2.4 Class Imbalance Analysis

I found that the dataset exhibits a **severe long-tail distribution**:

| Ingredient Rank | Example | Occurrences | % of Dishes |
|-----------------|---------|-------------|-------------|
| Top 1 | Olive oil | 1,653 | 62.9% |
| Top 5 | Pepper | 747 | 28.4% |
| Top 20 | White rice | 316 | 12.0% |
| Bottom 50% | (rare ingredients) | <50 each | <2% |

**Critical Issue:** With ~12.5 samples per class on average (2,628 ÷ 209), and heavy long-tail distribution, many classes have **<10 training samples**.

### 2.5 Nutritional Value Distribution

| Nutrient | Min | Max | Mean | Std | Concern |
|----------|-----|-----|------|-----|---------|
| Calories | 0 | 3,943 | 271 | 223 | High variance, outliers present |
| Fat (g) | 0 | 875 | 11.3 | 25 | Extreme outliers |
| Carbs (g) | 0 | 845 | 17.9 | 29 | Extreme outliers |
| Protein (g) | 0 | 147 | 15.2 | 19 | More reasonable range |

---

## 3. Training Results Analysis

### 3.1 Classifier Performance

| Metric | Value | Assessment |
|--------|-------|------------|
| Best Val F1 (Macro) | ~0.58-0.62 | Moderate — typical for 209-class multi-label |
| Best Val Loss | ~0.015-0.020 | Low loss, but F1 is the true metric |
| Training Stability | Low variance | Stable convergence |
| Convergence | Epoch ~100 | Reasonable |

**My Interpretation:**
- F1-Macro of 0.58-0.62 means the model correctly identifies ingredients **~60% of the time** on average across all classes.
- For **common ingredients** (olive oil, garlic, salt), precision/recall is likely **>80%**.
- For **rare ingredients** (<50 samples), performance is likely **<30%** or random.

### 3.2 Regressor Performance

| Metric | Value | Assessment |
|--------|-------|------------|
| Best Val MAE | ~55-70 kCal | Moderate — ~25% relative error |
| Best Val Loss | ~0.08-0.09 | Huber loss, not directly interpretable |
| Training Stability | High variance | Late-phase instability detected |
| Best Checkpoint | Epoch ~50-70 | Earlier than max epochs |

**My Interpretation:**
- MAE of 55-70 kCal on average dish of 271 kCal = **~20-26% relative error**
- For a 500 kCal meal, my prediction could be off by **±70-100 kCal**
- The high variance in late training suggests **overfitting or learning rate issues**

---

## 4. Critical Gaps & Limitations

### 4.1 Dataset Limitations (CRITICAL)

| Issue | Impact | Severity |
|-------|--------|----------|
| **Small sample size (2,628)** | Insufficient for 209-class learning | 🔴 Critical |
| **Severe class imbalance** | Rare ingredients unlearnable | 🔴 Critical |
| **Single dataset bias** | Nutrition5k is US-centric, cafeteria food | 🟡 High |
| **Missing real-world diversity** | No home-cooked, restaurant, or ethnic variety | 🟡 High |
| **Fixed camera angles** | Overhead only; real users photograph at angles | 🟠 Medium |

### 4.2 Model Limitations

| Issue | Impact | Severity |
|-------|--------|----------|
| **No portion size estimation** | Calories depend heavily on quantity | 🔴 Critical |
| **No depth information used** | Depth maps available but I didn't use them | 🟡 High |
| **Single image input** | No multi-view fusion | 🟠 Medium |
| **No uncertainty quantification** | The model doesn't know when it's wrong | 🟡 High |

### 4.3 Evaluation Gaps I Need to Address

| Issue | My Concern |
|-------|---------|
| **No per-class F1 breakdown** | Which ingredients actually work |
| **No test set evaluation shown** | Validation metrics may not generalize |
| **No real-world A/B testing** | Lab performance ≠ production performance |

---

## 5. Production Readiness Assessment

### 5.1 For React App Integration

#### What WILL Work ✅
- **Common ingredient detection:** Olive oil, garlic, chicken, rice, vegetables
- **Rough calorie ballpark:** ±100 kCal for simple, single-component dishes
- **Fast inference:** EfficientNetV2-B0 is mobile-optimized (~7.1M params)

#### What WON'T Work ❌
- **Rare/ethnic ingredients:** Saffron, miso, tamarind, etc.
- **Accurate portion estimation:** I have no mechanism to understand "how much"
- **Mixed/complex dishes:** Casseroles, stews, layered foods
- **Consistent calorie accuracy:** My 20-26% error is too high for health tracking

---

## 6. Conclusions

### 6.1 For Thesis

Through this work, a viable proof-of-concept for decoupled multi-task learning in food recognition, addressing the "Regression Bully" problem through architecture separation was developed.

**Assessment:**
- The model achieves **reasonable performance given severe data constraints** (2,628 samples, 209 classes)
- F1-Macro of ~0.60 is **competitive with published literature** on similar small-scale food datasets
- MAE of ~60 kCal is **in the expected range** but insufficient for clinical applications

**Limitations I Acknowledge:**
1. My results are **not generalizable** beyond Nutrition5k domain
2. Performance on rare ingredients is likely **near-random**
3. Calorie estimation without portion size is **fundamentally limited**

### 6.2 For Production App

| Verdict | Recommendation |
|---------|----------------|
| **Full autonomous use** | NOT READY |
| **Human-in-the-loop assistant** | VIABLE |
| **Ingredient suggestion tool** | RECOMMENDED |
| **Medical/clinical nutrition tracking** | ABSOLUTELY NOT |

**My Bottom Line:** I recommend deploying CarboTrackr as an **intelligent assistant that speeds up manual logging**, not as an autonomous nutrition tracker. My model is a helpful starting point, not a source of truth.

---


## Appendix: Key Metrics Summary

| Model | Metric | Value | Industry Benchmark | Gap |
|-------|--------|-------|-------------------|-----|
| Classifier | F1-Macro | ~0.60 | 0.70-0.80 (large datasets) | -15% |
| Classifier | Dataset Size | 2,628 | 50K+ typical | -95% |
| Regressor | MAE (kCal) | ~65 | ±30 kCal (commercial apps) | +100% |
| Regressor | Relative Error | ~24% | <10% (clinical) | +140% |

---
