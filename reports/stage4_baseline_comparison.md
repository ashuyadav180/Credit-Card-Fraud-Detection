# Stage 4: Baseline Models Repeated Stratified Cross-Validation
**Validation Scheme**: Repeated Stratified K-Fold (3 folds × 1 repeats = 3 evaluations)

| Model | PR-AUC (mean ± std) | ROC-AUC (mean ± std) | F1-Score (mean ± std) | Recall (mean ± std) | Precision (mean ± std) | MCC (mean ± std) |
|:------|:-------------------|:---------------------|:----------------------|:--------------------|:-----------------------|:-----------------|
| **Logistic Regression** | 0.9975 ± 0.0036 | 1.0000 ± 0.0000 | 0.9564 ± 0.0372 | 0.9697 ± 0.0429 | 0.9441 ± 0.0400 | 0.9565 ± 0.0373 |
| **Random Forest** | 0.9376 ± 0.0428 | 0.9998 ± 0.0002 | 0.6112 ± 0.2368 | 0.4798 ± 0.2335 | 1.0000 ± 0.0000 | 0.6663 ± 0.1885 |
| **Decision Tree** | 0.5289 ± 0.1951 | 0.8130 ± 0.1052 | 0.6965 ± 0.1644 | 0.6263 ± 0.2104 | 0.8333 ± 0.0471 | 0.7121 ± 0.1441 |
| **HistGradientBoosting** | 0.2035 ± 0.0446 | 0.5008 ± 0.0376 | 0.3357 ± 0.1331 | 0.3838 ± 0.0515 | 0.3344 ± 0.1801 | 0.3452 ± 0.1229 |
| **Simple Baseline (Dummy)** | 0.0017 ± 0.0001 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
