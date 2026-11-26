# Stage 4: Baseline Models Repeated Stratified Cross-Validation
**Validation Scheme**: Repeated Stratified K-Fold (3 folds × 1 repeats = 3 evaluations)

| Model | PR-AUC (mean ± std) | ROC-AUC (mean ± std) | F1-Score (mean ± std) | Recall (mean ± std) | Precision (mean ± std) | MCC (mean ± std) |
|:------|:-------------------|:---------------------|:----------------------|:--------------------|:-----------------------|:-----------------|
| **Logistic Regression** | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9778 ± 0.0314 | 0.9583 ± 0.0589 | 1.0000 ± 0.0000 | 0.9775 ± 0.0319 |
| **Random Forest** | 0.9954 ± 0.0065 | 0.9997 ± 0.0004 | 0.9524 ± 0.0673 | 0.9167 ± 0.1179 | 1.0000 ± 0.0000 | 0.9535 ± 0.0658 |
| **HistGradientBoosting** | 0.9917 ± 0.0118 | 0.9995 ± 0.0008 | 0.8755 ± 0.0951 | 0.7917 ± 0.1559 | 1.0000 ± 0.0000 | 0.8811 ± 0.0898 |
| **Decision Tree** | 0.6620 ± 0.0182 | 0.8717 ± 0.0483 | 0.7976 ± 0.0222 | 0.7500 ± 0.1021 | 0.8783 ± 0.0919 | 0.7968 ± 0.0136 |
| **Simple Baseline (Dummy)** | 0.0500 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
