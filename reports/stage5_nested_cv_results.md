# Stage 5: Hyperparameter Tuning with Nested Cross-Validation
**Validation Protocol**: 3-Fold Outer Stratified CV (Generalization Estimation) × 2-Fold Inner CV (Hyperparameter Optimization)

### Unbiased Nested-CV Performance

| Metric | Unbiased Nested-CV Score (mean ± std) |
|:-------|:-------------------------------------|
| **PR-AUC (Unbiased Nested CV)** | 1.0000 ± 0.0000 |
| **ROC-AUC (Unbiased Nested CV)** | 1.0000 ± 0.0000 |
| **F1-Score (Unbiased Nested CV)** | 0.9556 ± 0.0314 |
| **Recall (Unbiased Nested CV)** | 0.9167 ± 0.0589 |
| **Outer CV Folds** | 3 |
| **Inner CV Folds** | 2 |
| **Selected Estimator** | RandomForestClassifier |

### Selected Best Hyperparameters
```json
{
  "max_depth": 6,
  "min_samples_split": 2,
  "n_estimators": 50
}
```
