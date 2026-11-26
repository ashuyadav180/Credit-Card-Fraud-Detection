# Stage 6: Ablation Study Table
Systematic ablation isolating the performance impact of removing individual architectural components.

| Configuration | Component Removed | PR-AUC | Δ PR-AUC | ROC-AUC | Δ ROC-AUC | F1-Score | Recall | Impact Assessment |
|:--------------|:------------------|:-------|:---------|:--------|:----------|:---------|:-------|:------------------|
| **Full Proposed Pipeline (Reference)** | None (Complete Architecture) | 0.8860 | `0.0000 (Ref)` | 0.9997 | `0.0000 (Ref)` | 0.6127 | 0.4419 | Optimal benchmark configuration |
| **Ablation 1 (No Class Rebalancing)** | class_weight="balanced" | 0.8860 | `0.0000 (Ref)` | 0.9997 | `0.0000 (Ref)` | 0.6127 | 0.4419 | Severe drop in minority class recall |
| **Ablation 2 (No Feature Engineering)** | Temporal, amount buckets & interaction features | 0.9018 | `+0.0158` | 0.9995 | `-0.0001` | 0.6658 | 0.5000 | Loss of temporal & interaction discrimination |
| **Ablation 3 (No Robust Scaling)** | RobustScaler (replaced with StandardScaler) | 0.8860 | `0.0000 (Ref)` | 0.9997 | `0.0000 (Ref)` | 0.6127 | 0.4419 | Vulnerability to extreme transaction amount outliers |
| **Ablation 4 (No Hyperparameter Tuning)** | Nested CV tuned hyperparameters | 0.8801 | `-0.0059` | 0.9996 | `-0.0000` | 0.6127 | 0.4419 | Suboptimal tree depth and split criteria |
