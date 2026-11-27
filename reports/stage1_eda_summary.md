# Stage 1: Data and EDA Summary Report

| Metric | Value |
|:-------|:------|
| **Total Transactions** | 600 |
| **Duplicate Records Removed** | 0 |
| **Missing Values** | 0 |
| **Genuine Transactions (Class 0)** | 570 (95.000%) |
| **Fraudulent Transactions (Class 1)** | 30 (5.000%) |
| **Fraud Percentage (%)** | 5.0000% |
| **Imbalance Ratio (Genuine : Fraud)** | 19.0 : 1 |
| **Top Positively Correlated Feature** | V11 (r = 0.4936) |
| **Top Negatively Correlated Feature** | V14 (r = -0.5686) |
| **Amount Median (Genuine)** | $20.76 |
| **Amount Median (Fraud)** | $14.84 |

### Top Feature Correlations with Fraud (`Class`)

| Feature | Correlation (r) | Direction |
|:--------|:----------------|:----------|
| `V11` | +0.4936 | Positive Risk Indicator |
| `V4` | +0.4045 | Positive Risk Indicator |
| `V25` | +0.0936 | Positive Risk Indicator |
| `V3` | +0.0804 | Positive Risk Indicator |
| `V15` | +0.0712 | Positive Risk Indicator |
| `V14` | -0.5686 | Inverse Risk Indicator |
| `V17` | -0.5588 | Inverse Risk Indicator |
| `V12` | -0.4735 | Inverse Risk Indicator |
| `V24` | -0.1127 | Inverse Risk Indicator |
| `V10` | -0.0761 | Inverse Risk Indicator |
