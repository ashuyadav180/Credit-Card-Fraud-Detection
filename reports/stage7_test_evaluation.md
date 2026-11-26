# Stage 7: Held-Out Test Set Single Evaluation Report
**Integrity Guarantee**: Evaluated exactly ONCE on the quarantined test set using the frozen pipeline.

| Evaluation Metric | Test Score | Metric Description |
|:------------------|:-----------|:-------------------|
| **PR-AUC (Average Precision)** | `0.9207` | Primary performance metric for extreme imbalance |
| **ROC-AUC** | `0.9999` | Area under receiver operating characteristic |
| **Recall (Sensitivity)** | `0.3750` | Fraction of actual fraud successfully detected |
| **Precision** | `1.0000` | Fraction of flagged transactions that are genuine fraud |
| **F1-Score** | `0.5455` | Harmonic mean of precision and recall |
| **F2-Score (β=2)** | `0.4286` | Recall-emphasizing metric (higher cost on false negatives) |
| **Matthews Corr Coef (MCC)** | `0.6121` | Balanced correlation between prediction and truth |
| **Balanced Accuracy** | `0.6875` | Macro-average recall across both classes |
| **Accuracy** | `0.9990` | Overall fraction of correct classifications |
| **True Positives (TP)** | `3` | Correctly caught fraudulent transactions |
| **False Negatives (FN)** | `5` | Fraudulent transactions missed (critical loss) |
| **False Positives (FP)** | `0` | Genuine transactions falsely flagged (friction) |
| **True Negatives (TN)** | `4992` | Correctly verified genuine transactions |
| **Optimal F1 Threshold** | `0.1402` | Threshold maximizing F1 to 0.8889 |
