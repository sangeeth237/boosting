# XGBoost for Imbalanced Datasets

This project demonstrates how XGBoost handles imbalanced classification problems compared to traditional algorithms.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python imbalanced_xgboost.py
```

## Strategies Compared

1. **SVM** - Baseline
2. **Random Forest** - Baseline
3. **XGBoost (default)** - No imbalance handling
4. **XGBoost (scale_pos_weight)** - Adjusts weight for minority class
5. **XGBoost + SMOTE** - Synthetic oversampling

## Key Findings

XGBoost with `scale_pos_weight` or SMOTE significantly improves minority class recall while maintaining overall performance.
