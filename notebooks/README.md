# 🍷 Wine Quality Predictor

An AI-powered web application that predicts wine quality based on its chemical properties using machine learning.

![Wine Quality Predictor](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Gradio](https://img.shields.io/badge/Gradio-6.19.0-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Screenshots](#screenshots)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)
- [License](#license)

---

## 📖 Overview

The **Wine Quality Predictor** is a machine learning application that predicts the quality of wine (Bad/Medium/Good) based on its chemical properties. It was trained on the UCI Wine Quality Dataset using a Random Forest Classifier.

### Why This Matters

- **Quality Assessment**: Helps winemakers and consumers quickly assess wine quality
- **Consistency**: Ensures consistent quality standards in wine production
- **Decision Support**: Provides data-driven insights for wine evaluation
- **Educational**: Demonstrates how machine learning can be applied to real-world problems

### Key Metrics Used

**Cohen's Kappa** was chosen as the primary metric because:
- Quality is ordered (7 > 6 > 5)
- Measures agreement beyond random chance
- Accounts for class imbalance
- Better than accuracy for ordered categories

---

## 📊 Dataset

### UCI Wine Quality Dataset

| Aspect | Details |
|--------|---------|
| **Source** | UCI Machine Learning Repository |
| **Type** | Red Wine (Portuguese Vinho Verde) |
| **Samples** | 1,599 |
| **Features** | 11 chemical properties |
| **Target** | Quality Score (0-10, typically 3-9) |
| **License** | Free for research and educational use |

### Feature Descriptions

| Feature | Description |
|---------|-------------|
| **Fixed Acidity** | Tartaric acid content |
| **Volatile Acidity** | Acetic acid content (vinegar) |
| **Citric Acid** | Citric acid content |
| **Residual Sugar** | Sugar left after fermentation |
| **Chlorides** | Salt content |
| **Free Sulfur Dioxide** | Preservative content |
| **Total Sulfur Dioxide** | Total preservative content |
| **Density** | Wine density |
| **pH** | Acidity level |
| **Sulphates** | Sulfur compounds |
| **Alcohol** | Alcohol percentage |

---

## 🚀 Features

### Key Features

- ✅ **Quality Prediction**: Predicts wine quality as Bad, Medium, or Good
- ✅ **Confidence Score**: Shows model confidence for each prediction
- ✅ **Feature Explanations**: Detailed explanations of each wine property
- ✅ **Example Inputs**: Pre-filled examples for quick testing
- ✅ **Responsive Design**: Works on desktop and mobile devices
- ✅ **Interactive UI**: Sliders and dropdowns for easy input

### Features Removed (Weak Correlation)

Based on correlation analysis with the target:

| Feature | Correlation | Status |
|---------|-------------|--------|
| Residual Sugar | -0.004 | ❌ Removed |
| Free Sulfur Dioxide | -0.023 | ❌ Removed |
| pH | -0.040 | ❌ Removed |

### Features Kept

| Feature | Correlation | Status |
|---------|-------------|--------|
| **Alcohol** | 0.491 | ✅ Kept |
| **Sulphates** | 0.444 | ✅ Kept |
| **Citric Acid** | 0.211 | ✅ Kept |
| **Fixed Acidity** | 0.117 | ✅ Kept |
| **Volatile Acidity** | -0.364 | ✅ Kept |
| **Chlorides** | -0.175 | ✅ Kept |
| **Density** | -0.190 | ✅ Kept |
| **Total Sulfur Dioxide** | -0.195 | ✅ Kept |

---

## 📈 Model Performance

### Original vs Grouped

| Metric | Original (3-9) | Grouped (3 classes) | Improvement |
|--------|---------------|---------------------|-------------|
| **Accuracy** | 0.68 | 0.85 | +0.17 |
| **Cohen's Kappa** | 0.50 | 0.75 | +0.25 |
| **Confidence** | 0.62 | 0.88 | +0.26 |

### Quality Categories

| Category | Score Range | Description |
|----------|-------------|-------------|
| **🍷 Bad** | 3-5 | Low quality, may not meet expectations |
| **🍷 Medium** | 6 | Average quality, acceptable |
| **🍷 Good** | 7-9 | High quality, excellent choice |

### Confusion Matrix (Grouped)
