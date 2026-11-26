# Stage 5: Hyperparameter Tuning with Nested Cross-Validation
**Validation Protocol**: 3-Fold Outer Stratified CV (Generalization Estimation) × 2-Fold Inner CV (Hyperparameter Optimization)

### Unbiased Nested-CV Performance

| Metric | Unbiased Nested-CV Score (mean ± std) |
|:-------|:-------------------------------------|
| **PR-AUC (Unbiased Nested CV)** | 0.8509 ± 0.0786 |
| **ROC-AUC (Unbiased Nested CV)** | 0.9995 ± 0.0003 |
| **F1-Score (Unbiased Nested CV)** | 0.6127 ± 0.0173 |
| **Recall (Unbiased Nested CV)** | 0.4419 ± 0.0179 |
| **Outer CV Folds** | 3 |
| **Inner CV Folds** | 2 |
| **Selected Estimator** | RandomForestClassifier |

### Selected Best Hyperparameters
```json
{
  "max_depth": 10,
  "min_samples_split": 2,
  "n_estimators": 100
}
```
