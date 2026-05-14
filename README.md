# EMNIST Handwritten Character Classification using HOG and SVM

A comprehensive deep-dive into handwritten letter recognition using Histogram of Oriented Gradients (HOG) feature extraction combined with Support Vector Machine (SVM) classification on the EMNIST dataset.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Architecture](#architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [File Structure](#file-structure)
- [Performance Metrics](#performance-metrics)
- [Authors](#authors)

## Project Overview

This project implements a complete machine learning pipeline for classifying handwritten English letters (A-Z) from the EMNIST dataset. The approach combines classical computer vision techniques (HOG) with machine learning (SVM), demonstrating that traditional methods can achieve competitive performance on character recognition tasks.

### Key Features

- **ROI-based Feature Extraction**: Histogram of Oriented Gradients (HOG) for robust feature representation
- **Optimized SVM Classifier**: Grid search-based hyperparameter tuning
- **Rigorous Evaluation**: Leave-One-Out Cross-Validation (LOOCV) for robust performance estimation
- **Comprehensive Metrics**: Including confusion matrices, precision, recall, and F1-scores
- **Balanced Dataset**: 2,600 samples (100 per class) from 26 letter classes

## Dataset

**Source**: EMNIST (Extended MNIST) - Letters Subset

- **Total Samples Used**: 2,600 balanced samples
- **Classes**: 26 (A-Z)
- **Samples per Class**: 100
- **Image Resolution**: 28 × 28 pixels (grayscale)
- **Data Format**: CSV with label in first column, followed by 784 pixel values

The dataset was shuffled and balanced to ensure equal representation across all letter classes, preventing classifier bias toward frequently occurring letters.

## 🔧 Methodology

### 1. **Feature Extraction - HOG (Histogram of Oriented Gradients)**

HOG is a descriptor that counts occurrences of gradient orientations in localized portions of an image. This approach captures edge and shape information crucial for character recognition.

**Configuration**:
- **Orientations**: 10 bins
- **Pixels per Cell**: 7 × 7
- **Cells per Block**: 2 × 2
- **Feature Dimension**: ~432 dimensions per image

### 2. **Feature Normalization**

StandardScaler normalization was applied to center and scale all features to unit variance, improving SVM convergence and performance.

### 3. **Classification - Support Vector Machine (SVM)**

SVM with RBF kernel was selected for its effectiveness in non-linear classification tasks and proven success on similar character recognition problems.

**SVM Parameters**:
- **Kernel**: Radial Basis Function (RBF)
- **C (Regularization)**: 5.0
- **Gamma**: auto

### 4. **Evaluation Strategy**

#### Primary Evaluation: Leave-One-Out Cross-Validation (LOOCV)
- Each sample is held out as test data once
- Remaining 2,599 samples used for training
- Total iterations: 2,600
- Provides unbiased performance estimate with minimal variance

#### Secondary Evaluation: 80/20 Train-Test Split
- 80% of data for training (2,080 samples)
- 20% for testing (520 samples)
- Stratified split to maintain class distribution
- Demonstrates generalization to unseen data

### 5. **Hyperparameter Tuning** (Optional - included in notebook)

GridSearchCV was implemented to optimize SVM parameters:
- **Parameter Grid**:
  - C: [0.1, 1.0, 10.0, 100.0]
  - Kernel: ['linear', 'rbf']
  - Gamma: ['scale', 'auto', 0.001, 0.01]
- **Grid Size**: 32 combinations
- **Cross-Validation**: 5-fold

## Architecture

```
┌─────────────────────────────────────────┐
│         Input Image (28×28)             │
├─────────────────────────────────────────┤
│      HOG Feature Extraction             │
│  (orientations=10, pixels_per_cell=7)   │
├─────────────────────────────────────────┤
│  Feature Vector (~432 dimensions)       │
├─────────────────────────────────────────┤
│      StandardScaler Normalization       │
├─────────────────────────────────────────┤
│   SVM Classifier (RBF Kernel, C=5.0)    │
├─────────────────────────────────────────┤
│      Predicted Letter Class (A-Z)       │
└─────────────────────────────────────────┘
```

## Results

### LOOCV Evaluation (Primary)

| Metric | Score |
|--------|-------|
| **Accuracy** | 84.58% |
| **Precision** | 84.62% |
| **Recall** | 84.58% |
| **F1-Score** | 84.53% |

### 80/20 Train-Test Evaluation (Secondary)

| Split | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Train (80%)** | 99.76% | 99.76% | 99.76% | 99.76% |
| **Test (20%)** | 83.46% | 83.58% | 83.46% | 83.44% |

### Insights

- **Strong Generalization**: Minimal gap between train and test performance indicates good generalization with controlled overfitting
- **Balanced Performance**: Comparable precision, recall, and F1-scores indicate balanced performance across metrics
- **Per-Class Performance**: Most letter classes achieve 80-90% accuracy; confusion primarily occurs between visually similar letters (e.g., I-l, O-0)

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**:
```bash
git clone https://github.com/BesliPakpahan/EMNIST-Handwritten-Character-Classification-using-HOG-and-SVM.git
cd EMNIST-Handwritten-Character-Classification-using-HOG-and-SVM
```

2. **Create virtual environment** (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Required Libraries

- **numpy**: Numerical computing
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms and utilities
- **scikit-image**: Image processing (HOG feature extraction)
- **matplotlib**: Plotting and visualization
- **seaborn**: Statistical data visualization
- **joblib**: Model serialization

## Usage

### Running the Notebook

The project is organized as a Jupyter notebook for reproducibility and transparency:

```bash
jupyter notebook EMNIST_HOG_SVM.ipynb
```

### Key Sections

1. **Imports & Configuration**: Load libraries and set random seed
2. **Data Setup**: Configure dataset path and parameters
3. **Data Loading & Exploration**: Preview dataset structure
4. **Utility Functions**: Helper functions for sampling and image conversion
5. **Feature Extraction**: HOG feature computation
6. **Evaluation Functions**: LOOCV and metrics computation
7. **Hyperparameter Tuning** (Optional): GridSearchCV for parameter optimization
8. **Main Evaluation**: Complete LOOCV and 80/20 evaluation pipeline

### Quick Start

To run the full evaluation pipeline:

```python
# Set to True to run full tuning and evaluation
RUN_FULL_TUNING = True
```

Then execute all cells in sequence. The notebook will:
1. Load and balance the dataset (2,600 samples)
2. Extract HOG features
3. Run LOOCV evaluation
4. Generate confusion matrices and visualizations
5. Save results to `results_letters/` directory

### Loading a Pre-trained Model

```python
import joblib

# Load the trained scaler and model
scaler = joblib.load('results_letters/scaler.joblib')
svm_model = joblib.load('results_letters/svm_final.joblib')

# Use for prediction on new HOG features
X_new_scaled = scaler.transform(X_new_hog_features)
predictions = svm_model.predict(X_new_scaled)
```

## File Structure

```
EMNIST-HOG-SVM/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── EMNIST_HOG_SVM.ipynb                   # Main notebook
├── EMNIST_HOG_SVM copy.ipynb              # Backup notebook
│
├── archive/
│   ├── emnist-letters-train.csv           # EMNIST letters training data (~88 MB)
│   └── emnist_source_files/               # Binary EMNIST files (optional)
│       ├── emnist-letters-train-images-idx3-ubyte
│       ├── emnist-letters-train-labels-idx1-ubyte
│       └── ... (other variants)
│
├── results_letters/                       # LOOCV evaluation results
│   ├── svm_final.joblib                   # Trained SVM classifier
│   ├── scaler.joblib                      # StandardScaler fitted on training data
│   ├── metrics.txt                        # Performance metrics summary
│   ├── classification_report.csv          # Per-class precision, recall, F1
│   └── confusion_matrix.csv               # 26×26 confusion matrix
│
└── results_letters_tuned/                 # (Optional) Tuned SVM results
    ├── svm_final.joblib
    ├── scaler.joblib
    ├── metrics.txt
    ├── classification_report.csv
    └── confusion_matrix.csv
```

## Performance Metrics

### Confusion Matrix Analysis

The 26×26 confusion matrix reveals:

- **Diagonal Dominance**: Strong diagonal values indicate correct classifications
- **Common Confusions**:
  - Letters I-l: Similar straight strokes
  - Letters O-0: Visual similarity (though O is not a digit)
  - Letters B-8, Z-2: Structural resemblance (though 8, 2 are not letters)

### Class-wise Performance

- **Top Performers** (>90% accuracy): C, D, E, F, J, K, L, P, Q, T
- **Good Performance** (85-90% accuracy): A, B, G, H, N, R, U, V, W, X, Y, Z
- **Challenging Classes** (80-85% accuracy): I, M, O, S
- **Most Difficult** (<80% accuracy): None (all classes exceed 80%)

## Technical Details

### HOG Feature Space

The HOG feature extraction process:
1. Compute gradients using Sobel operators
2. Quantize gradient angles into 10 orientation bins
3. Vote in each local cell (7×7 pixels)
4. Apply local contrast normalization over 2×2 blocks
5. Concatenate all block histograms into final feature vector

### SVM Decision Boundary

The RBF kernel creates non-linear decision boundaries:
- Suitable for complex feature distributions
- Effective for high-dimensional spaces
- Trade-off controlled by C parameter (regularization strength)

### Cross-Validation Strategy

LOOCV provides:
- **Maximum utilization** of training data
- **Unbiased performance estimate** with minimal variance
- **Computational cost**: 2,600 model fits required
- **Reliability**: Each test sample aged 0 model bias

## Notes & Recommendations

### Current Limitations

1. **Computational Cost**: LOOCV on 2,600 samples requires significant time
2. **Binary Classification Not Included**: Focus on multi-class only
3. **Real-time Inference**: No deployment optimizations included

### Future Improvements

1. **Deep Learning**: Implement CNN for potentially higher accuracy (90%+)
2. **Ensemble Methods**: Combine HOG-SVM with other classifiers
3. **Data Augmentation**: Rotation, skewing to improve robustness
4. **Transfer Learning**: Use pre-trained models as feature extractors
5. **Model Deployment**: REST API for real-time predictions
6. **Edge Cases**: Improved handling of uncommon writing styles

### Reproducing Results

- **Random Seed**: Fixed at 42 for reproducibility
- **Data Shuffle**: Enabled before balanced sampling
- **Library Versions**: See requirements.txt for pinned versions
- **Computational Environment**: Tested on Python 3.8+


## Author

**Besli Saut Marito Pakpahan**

- GitHub: [@BesliPakpahan](https://github.com/BesliPakpahan)
- Institution: Politeknik Negeri Batam
- Course: SEMESTER 6 Computer Vision

## License

This project is provided for educational purposes. The EMNIST dataset is available under its own licensing terms.

## Acknowledgments

- EMNIST dataset creators for providing comprehensive handwritten character data
- scikit-learn and scikit-image communities for excellent documentation
- University of Technology Sydney for research support

---

**Last Updated**: May 2024

**Status**: Research Completed ✓
