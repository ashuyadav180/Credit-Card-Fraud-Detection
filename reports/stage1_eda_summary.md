# Stage 1: Data and EDA Summary Report

| Metric | Value |
|:-------|:------|
| **Total Transactions** | 25,000 |
| **Duplicate Records Removed** | 0 |
| **Missing Values** | 0 |
| **Genuine Transactions (Class 0)** | 24,958 (99.832%) |
| **Fraudulent Transactions (Class 1)** | 42 (0.168%) |
| **Fraud Percentage (%)** | 0.1680% |
| **Imbalance Ratio (Genuine : Fraud)** | 594.2 : 1 |
| **Top Positively Correlated Feature** | V4 (r = 0.1024) |
| **Top Negatively Correlated Feature** | V14 (r = -0.1333) |
| **Amount Median (Genuine)** | $20.09 |
| **Amount Median (Fraud)** | $13.47 |

### Top Feature Correlations with Fraud (`Class`)

| Feature | Correlation (r) | Direction |
|:--------|:----------------|:----------|
| `V4` | +0.1024 | Positive Risk Indicator |
| `V11` | +0.0930 | Positive Risk Indicator |
| `V16` | +0.0115 | Positive Risk Indicator |
| `V6` | +0.0090 | Positive Risk Indicator |
| `V1` | +0.0081 | Positive Risk Indicator |
| `V14` | -0.1333 | Inverse Risk Indicator |
| `V12` | -0.1196 | Inverse Risk Indicator |
| `V17` | -0.1172 | Inverse Risk Indicator |
| `Amount` | -0.0112 | Inverse Risk Indicator |
| `V24` | -0.0109 | Inverse Risk Indicator |
